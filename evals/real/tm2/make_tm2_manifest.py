"""Writes <out>/{marks.json, trials.json, trial_sheet.csv} for the TM2 myAGV chain experiment.

Chains start/end at R1 on concrete: the four TM2-carpet subtasks were dropped (Nov 25, before any counted run) because in-place turns slip on carpet. Route coordinate p (m) runs along the route, corridor entrance = 0 (positions past the corridor re-anchored to the Nov 24 tape measurements). Measured so far: S0 -> TM2 door 4.27,
TM2 door -> corridor entrance 5.97, corridor 19.56. Everything else is a video estimate; route_m values are
|p_start - p_goal| until replaced by tape-measured numbers (route_m_status says which).
"""
import csv
import json
import os
import sys

OUT = sys.argv[1]

# name: (p, area, category, type, text, ambiguous)
MARKS = {
    "R1": (-4.57, "Robotics lab", "aloha_table", "description", "the robot table with a black computer tower and a yellow emergency stop button, right beside the row of tall black glass-door enclosures", True),
    "G1": (4.0, "Corridor", "rolling_trash_bin", "description", "the large grey rolling trash bin at the corner where the hallway turns, below the floor map sign", True),
    "G2": (19.23, "Corridor", "trash_can", "description", "the slim grey trash can propping open the door at the end of the corridor", True),
    "G3": (2.0, "Corridor", "stairwell_door", "object", "Find the stairwell exit door.", False),
    "G4": (29.42, "Lobby", "potted_plant", "description",
           "the potted plant on the floor in front of the white double doors", True),
    "G5": (25.45, "Microkitchen", "waste_counter", "description",
           "the white counter with round holes for waste sorting", False),
    "G6": (28.45, "Microkitchen", "refrigerator", "description", "the tall glass-door refrigerator next to the white water dispenser", True),
    "G7": (33.3, "Kitchen", "planter", "description",
           "the dark brown planter box with a tall tree next to the long wood dining table", True),
    "G8": (34.24, "Kitchen", "dining_table", "description", "the long wooden table on tan drum-shaped bases with orange and grey chairs around it", True),
    "G9": (38.5, "Kitchen", "plant_pot", "description",
           "the white round plant pot next to the dark brown planter boxes", True),
    "G10": (42.62, "Hall junction", "standing_sign", "description", "the white standing sign near the glass doors", False),
    "G11": (49.4, "Lounge", "armchair", "description",
            "the pair of green armchairs closest to the white standing sign", True),
    "G12": (52.4, "Lounge", "android_statue", "object", "Find the green Android statue.", False),
    "G14": (52.83, "Game room", "ping_pong_table", "description", "the ping-pong table closest to the shelves", True),
    "G15": (54.5, "Game room", "pouf", "description", "the knitted pouf in front of the shelves", False),
    "G16": (56.5, "Game room", "floor_lamp", "description", "the orange floor lamp next to the yellow round chair", False),
}

CHAINS = {
    "O1": ["R1", "G1", "G4", "G6", "G8", "G10", "G11", "G14"],
    "I1": ["G14", "G16", "G12", "G9", "G5", "G2", "R1"],
    "O2": ["R1", "G3", "G2", "G5", "G7", "G10", "G12", "G15"],
    "I2": ["G15", "G14", "G11", "G8", "G6", "G4", "G1", "R1"],
}

IN = 0.0254
# Tape-measured walkable distances (inches, Nov 24), mark to mark; used in both directions.
MEASURED_IN = {
    ("S0", "R1"): 168 + 138,   # S0 -> TM2 door 168, TM2 door -> ALOHA 3 138 (ALOHA 3 is a 2.1 m detour off the direct path)
    ("R1", "G1"): 180 + 113,   # ALOHA 3 -> corridor entrance 180, entrance -> floor map 113
    ("G1", "G4"): 640 + 388,   # floor map -> corridor end 640, corridor end -> lobby plant 388 (straight ahead)
    ("G6", "G8"): 228,         # fridge -> red-chair table
    ("G8", "G10"): 330,        # red-chair table -> standing sign
    ("G10", "G11"): 267,       # standing sign -> green armchairs (pair closest to the sign)
    ("G11", "G14"): 135,       # armchairs -> ping-pong table
    ("G11", "G8"): 267 + 330,  # via the standing sign
    ("G4", "G6"): 180 + 260,   # lobby plant -> fridge
    ("G14", "G16"): 210,       # ping-pong -> floor lamp (lamp moved next to the recorded ping-pong table)
    ("G16", "G12"): 130 + 140 + 107,  # floor lamp -> Android statue
    ("G12", "G9"): 645,        # Android -> white pot near the kitchen
    ("G9", "G5"): 513,         # white pot -> waste counter (= the microkitchen table corner)
    ("G5", "G2"): 152,         # waste counter -> trash can near the corridor end
    ("G2", "R1"): 757 + 180,   # trash can -> corridor entrance 757, entrance -> ALOHA 3 180
    ("G2", "G1"): 757 - 113,   # both along the corridor
    ("R1", "T1"): 250,         # ALOHA 3 -> black office chair in the TM2 lab
}
MEASURED = {}
for (a, b), inches in MEASURED_IN.items():
    MEASURED[(a, b)] = MEASURED[(b, a)] = round(inches * IN, 2)

RUNS = [  # (run, session, chain, mode) -- fixed order, balanced by chain pair
    (1, "Tue", "O1", "zeroshot"), (2, "Tue", "I1", "zeroshot"), (3, "Tue", "O1", "landmark"), (4, "Tue", "I1", "landmark"),
    (5, "Wed", "O2", "landmark"), (6, "Wed", "I2", "landmark"), (7, "Wed", "O2", "zeroshot"), (8, "Wed", "I2", "zeroshot"),
    (9, "Thu", "O1", "vlm_map"), (10, "Thu", "I1", "vlm_map"), (11, "Thu", "O2", "vlm_map"), (12, "Thu", "I2", "vlm_map"),
    (13, "Fri/Sat", "O1", "vlm"), (14, "Fri/Sat", "I1", "vlm"), (15, "Fri/Sat", "O2", "vlm"), (16, "Fri/Sat", "I2", "vlm"),
]


def bin_of(d):
    return "short" if d <= 4.0 else ("medium" if d <= 10.0 else "long")


def main():
    os.makedirs(OUT, exist_ok=True)
    marks = {n: {"position": [p, 0.0, 0.0], "heading": 0.0, "area": a,
                 "note": "route coordinate p along x (corridor entrance = 0); --no_lidar: tape mark is the truth"}
             for n, (p, a, *_rest) in MARKS.items()}
    episodes, index = [], {}
    for chain, seq in CHAINS.items():
        for k, (start, goal) in enumerate(zip(seq, seq[1:]), 1):
            p0, p1 = MARKS[start][0], MARKS[goal][0]
            measured = (start, goal) in MEASURED
            d = MEASURED[(start, goal)] if measured else round(abs(p1 - p0), 1)
            _, area, cat, typ, text, amb = MARKS[goal]
            ep = {"episode_id": f"{chain}_{k}_{start}-{goal}", "chain": chain, "subtask_in_chain": k, "start": start,
                  "tasks": [{"category": cat, "type": typ, "text": text, "goals": [goal], "route_m": d,
                             "route_m_status": "measured" if measured else "est",
                             "bin": bin_of(d), "ambiguous": amb, "goal_area": area}]}
            index.setdefault(chain, []).append(len(episodes))
            episodes.append(ep)
    trials = {"scene": "tm2", "marks": "marks.json", "episodes": episodes,
              "chains": {c: {"episodes": idx, "sequence": CHAINS[c]} for c, idx in index.items()}}
    with open(os.path.join(OUT, "marks.json"), "w") as f:
        json.dump(marks, f, indent=1)
    with open(os.path.join(OUT, "trials.json"), "w") as f:
        json.dump(trials, f, indent=1)
    cols = ["run", "session", "chain", "mode", "episode", "subtask_in_chain", "episode_id", "start_mark", "goal_mark",
            "goal_text", "goal_type", "ambiguous", "route_m", "route_m_status", "bin",
            "ended(stop|give_up|timeout|intervention|void)", "laser_m", "goal_in_view(y/n)", "success_0_5m",
            "success_1m", "success_1_5m", "steps", "wall_min", "planner_calls", "interventions", "wrong_turns",
            "people_present", "notes"]
    with open(os.path.join(OUT, "trial_sheet.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for run, session, chain, mode in RUNS:
            for e in index[chain]:
                ep = episodes[e]
                t = ep["tasks"][0]
                w.writerow([run, session, chain, mode, e, ep["subtask_in_chain"], ep["episode_id"], ep["start"],
                            t["goals"][0], t["text"], t["type"], "y" if t["ambiguous"] else "n", t["route_m"],
                            t["route_m_status"], t["bin"]] + [""] * (len(cols) - 15))
    for c, idx in index.items():
        bins = [episodes[i]["tasks"][0]["bin"] for i in idx]
        print(c, "episodes", " ".join(map(str, idx)), "|", {b: bins.count(b) for b in ("short", "medium", "long")})
    print("total subtasks per mode:", len(episodes))


if __name__ == "__main__":
    main()
