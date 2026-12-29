// ============================================================================
// Robo-Nav Project Website Configuration
// Edit this file to update title, authors, affiliations, links, or toggle
// anonymousMode: true for double-blind conference review (IROS / CoRL / RSS).
// ============================================================================
window.ROBONAV_CONFIG = {
  // Flip to true when finalizing authors & affiliations for paper submission.
  showAuthors: false,

  // Flip to true to show the BibTeX citation section once paper metadata is set.
  showBibtex: false,

  // Flip to true before sharing an anonymous review link (hides authors,
  // affiliations, GitHub repo link, and personal URLs).
  anonymousMode: false,

  // Flip to true while attaching videos to show exact drop-in filenames on placeholders.
  draftHints: false,

  venueBadge: "Robo-Nav · Simulation & Real-Robot Evaluation",
  shortName: "Robo-Nav",
  title: "Robo-Nav: Lightweight Text Landmark Maps for Long-Horizon Visual Navigation",
  subtitle:
    "A coordinate-free text landmark map built once from a single uncalibrated walkthrough tour improves long-horizon navigation across VLN policies, vision-language models, and real RGB-only robots.",

  authors: [
    { name: "Bridget Liu", url: "https://bridgetliu.com", affiliations: ["1", "2"] },
    { name: "Co-Author Placeholder", url: "", affiliations: ["1"] },
  ],
  affiliations: [
    { id: "1", name: "Google" },
    { id: "2", name: "Columbia University" },
  ],

  links: {
    paper: "",       // e.g. "https://arxiv.org/pdf/2701.XXXXX.pdf"
    arxiv: "",       // e.g. "https://arxiv.org/abs/2701.XXXXX"
    code: "",        // e.g. "https://github.com/robo-nav/robo-nav"
    dataset: "",     // optional HuggingFace / Drive link
  },

  // Central display-name mapping so internal/preview model IDs can be updated
  // in one place before public release / PubApprove.
  modelLabels: {
    "gemini-4-argon": "Gemini 4 Argon",
    "gemini-4-neon": "Gemini 4 Neon",
    "gemini-4-hydrogen": "Gemini 4 Hydrogen",
    "claude": "Claude",
    "lightnav": "LightNav-0",
    "internvla": "InternVLA-N1",
  },

  // Optional videos you can drop into videos/ later (auto-detected on load).
  videoSlots: {
    teaser: "videos/teaser.mp4",
    realRollouts: [
      {
        id: "real_o2_2",
        episode: 14,
        title: "O2 · 17.2 m Corridor Traverse (G3 → G2)",
        caption: "vlm_map traverses the full corridor to the slim grey trash can propping open the far door (0.75 m, 186 steps, 0 interventions).",
        src: "videos/O2_2_G3-G2.mp4",
        poster: "assets/real_frames/O2_2_G3-G2.jpg",
        badge: "vlm_map · 17.2 m · 0.75 m",
      },
      {
        id: "real_i2_5",
        episode: 24,
        title: "I2 · 11.2 m Potted Plant at Double Doors (G6 → G4)",
        caption: "vlm_map stops directly in front of the potted plant by the white double doors (0.40 m, 78 steps, 0 interventions).",
        src: "videos/I2_5_G6-G4.mp4",
        poster: "assets/real_frames/I2_5_G6-G4.jpg",
        badge: "vlm_map · 11.2 m · 0.40 m",
      },
      {
        id: "real_o2_6",
        episode: 18,
        title: "O2 · 9.8 m Green Android Statue (G10 → G12)",
        caption: "vlm_map navigates across the lounge to the green Android statue object goal (1.20 m, 108 steps, 0 interventions).",
        src: "videos/O2_6_G10-G12.mp4",
        poster: "assets/real_frames/O2_6_G10-G12.jpg",
        badge: "vlm_map · 9.8 m · 1.20 m",
      },
      {
        id: "real_o2_5",
        episode: 17,
        title: "O2 · 9.3 m Standing Sign by Glass Doors (G7 → G10)",
        caption: "vlm_map crosses from the dining area to the white standing sign near the glass doors (0.64 m, 67 steps, 0 interventions).",
        src: "videos/O2_5_G7-G10.mp4",
        poster: "assets/real_frames/O2_5_G7-G10.jpg",
        badge: "vlm_map · 9.3 m · 0.64 m",
      },
      {
        id: "real_i2_7",
        episode: 26,
        title: "I2 · 7.4 m Corridor-to-Lab Return (G1 → R1)",
        caption: "vlm_map turns into the robotics lab and stops cleanly beside the robot table (0.78 m, 88 steps, 0 interventions).",
        src: "videos/I2_7_G1-R1.mp4",
        poster: "assets/real_frames/I2_7_G1-R1.jpg",
        badge: "vlm_map · 7.4 m · 0.78 m",
      },
      {
        id: "real_o2_1",
        episode: 13,
        title: "O2 · 6.6 m Lab to Stairwell Exit Door (R1 → G3)",
        caption: "vlm_map exits the robotics lab and navigates cleanly to the stairwell exit door (1.06 m, 46 steps, 0 interventions).",
        src: "videos/O2_1_R1-G3.mp4",
        poster: "assets/real_frames/O2_1_R1-G3.jpg",
        badge: "vlm_map · 6.6 m · 1.06 m",
      },
    ],
    simRollouts: [
      {
        id: "sim_goat_best",
        title: "HM3D 4ok3usBNeis — Walkthrough Tour (Best GOAT Gain: +43 pts)",
        caption: "49 landmarks extracted from an 812-frame walkthrough tour. Landmark reaches 87.9% SR vs 44.8% zeroshot (SPL 0.402 vs 0.227).",
        src: "videos/tour_4ok3usBNeis.mp4",
        poster: "assets/posters/4ok3usBNeis.jpg",
        badge: "GOAT-Bench · Live MP4",
      },
      {
        id: "sim_goat_dense",
        title: "HM3D CrMo8WxCyVb — Dense Multi-Floor Tour (66 Landmarks)",
        caption: "66 landmarks across multi-story layout. Landmark achieves 71.4% SR and 0.504 SPL (vs 58.7% SR / 0.212 SPL zeroshot).",
        src: "videos/tour_CrMo8WxCyVb.mp4",
        poster: "assets/posters/CrMo8WxCyVb.jpg",
        badge: "GOAT-Bench · Live MP4",
      },
      {
        id: "sim_goat_worst",
        title: "HM3D p53SfW6mjZe — Sparse-Map Failure Case (20 Landmarks)",
        caption: "Only 20 landmarks captured during tour; landmark drops to 27.3% vs 34.8% zeroshot, showing why map coverage matters.",
        src: "videos/tour_p53SfW6mjZe.mp4",
        poster: "assets/posters/p53SfW6mjZe.jpg",
        badge: "Failure Analysis · Live MP4",
      },
      {
        id: "sim_mujoco",
        title: "MuJoCo ProcTHOR val_2 — Side-by-Side Rollout",
        caption: "Landmark mode solves 8/12 (8/9 excluding mismatched side-table label) vs 2/12 zeroshot using a 42-landmark coordinate-free map.",
        src: "videos/mujoco_val2_comparison.mp4",
        poster: "assets/posters/svBbv1Pavdk.jpg",
        badge: "MuJoCo Sim · Video Slot",
      },
    ],
  },

  bibtex: `@inproceedings{liu2027robonav,
  title     = {Robo-Nav: Lightweight Text Landmark Maps for Long-Horizon Visual Navigation},
  author    = {Liu, Bridget and Co-Authors},
  booktitle = {Preprint},
  year      = {2027}
}`,
};
