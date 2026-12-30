"""Landmark planner prompt and answer schema, shared by the MuJoCo and Habitat navigators."""

from typing import List

from robo_nav.claude import obj_schema

PLAN_SCHEMA = obj_schema({
    "observation": {"type": "string", "description": "what the robot camera shows right now"},
    "where_am_i": {"type": "string", "description": "position relative to landmarks in the map, or 'unsure'"},
    "action": {"type": "string", "enum": ["instruct", "look_around", "arrived", "give_up"]},
    "instruction": {"type": "string", "description": "the single next instruction for the driving policy ('' unless action is instruct)"},
    "plan": {"type": "array", "items": {"type": "string"}, "description": "remaining landmark steps after this one"},
})

PLAN_PHOTO_SCHEMA = obj_schema({
    "observation": {"type": "string", "description": "what the robot camera shows right now"},
    "where_am_i": {"type": "string", "description": "position relative to landmarks in the map, or 'unsure'"},
    "action": {"type": "string", "enum": ["instruct", "look_around", "view_landmark", "arrived", "give_up"]},
    "instruction": {"type": "string", "description": "the single next instruction for the driving policy ('' unless action is instruct)"},
    "landmark": {"type": "string", "description": "exact landmark name from the map whose stored photo you want to inspect ('' unless action is view_landmark)"},
    "plan": {"type": "array", "items": {"type": "string"}, "description": "remaining landmark steps after this one"},
})

# When the planner may declare arrival. 'old' is the wording of the first GOAT val_unseen run; 'new' aims
# at GOAT's success zone (0.25 m from a view point, i.e. close to the goal with it in view).
ARRIVE = {
    "old": "the goal is right in front of the robot (within about a meter)",
    "new": "the robot is right next to the goal: about an arm's length away, facing it, with the goal "
           "clearly in view in the center of the camera image",
}


def fov_note(hfov_deg: float, has_look_around: bool = True) -> str:
    deg = round(float(hfov_deg))
    if deg == 120:
        return "sees about 120 degrees"
    if hfov_deg < 80:
        scan = "turn or use 'look_around'" if has_look_around else "turn to scan left or right"
        return (f"sees only about {deg} degrees horizontally (narrow field of view: doorways and objects "
                f"off to the side are out of frame unless you {scan})")
    return f"sees about {deg} degrees"


def planner_system(map_md: str, camera: str = "about 20 cm above the floor", arrive: str = "old",
                   hfov_deg: float = 120.0, with_photos: bool = False) -> List[dict]:
    cam_line = (f"Its camera is {camera} and faces forward."
                if round(float(hfov_deg)) == 120
                else f"Its camera is {camera}, faces forward and {fov_note(hfov_deg, has_look_around=True)}.")
    text = (
        f"You guide a small wheeled robot through a building using only landmarks. {cam_line} "
        "You never know its coordinates; work out where it is "
        "from what the camera shows and the landmark map below, which you wrote earlier from a video of a "
        "walk through this building.\n\n"
        "A local driving policy executes your instructions. Give it one short instruction at a time that "
        "covers one landmark or a few meters, e.g. 'Go forward past the grey couch toward the wooden "
        "doors.', 'Turn left and go through the open doorway.', 'Go to the white fridge and stop.' It "
        "cannot see behind itself: to go somewhere behind, start the instruction with 'Turn around'. It "
        "stops when it thinks the instruction is done, then you see a new camera view.\n\n"
        "Rules: describe only physical things -- furniture, appliances, doors, wall corners, colors. Never "
        "name rooms or room types. Use action 'look_around' to get eight views (45 degrees apart) when you "
        f"cannot tell where the robot is, 'arrived' only when {ARRIVE[arrive]}, and 'give_up' only if the "
        "goal cannot be found.")
    if with_photos:
        text += (
            "\n\nEach landmark in the map also has a stored reference photo from the walkthrough tour. "
            "Use action 'view_landmark' with `landmark` set to an exact landmark name from the map (and "
            "`instruction: ''`) to inspect its stored photo -- this costs zero robot steps. Use it when "
            "you want to see what a landmark or goal looks like, disambiguate where you are, or compare "
            "against a nearby object before calling 'arrived' so you do not stop at a lookalike."
        )
    text += "\n\n# Landmark map\n\n" + map_md
    return [{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}]
