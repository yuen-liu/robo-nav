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
        id: "real_ep12",
        episode: 12,
        title: "23.8 m Corridor-to-Lab Return (G2 → R1)",
        caption: "vlm_map enters the corridor and robotics lab smoothly (1.35 m, 198 steps); vlm without a map wanders into the wrong corridor.",
        src: "videos/real_ep12_vlm_map.mp4",
        poster: "assets/real_frames/ep12_vlm_map.jpg",
        badge: "Real Robot · 23.8 m",
      },
      {
        id: "real_ep9",
        episode: 9,
        title: "16.4 m Multi-Room Search (G12 → G9)",
        caption: "vlm_map navigates past dark planter boxes straight to the white round plant pot (0.63 m, 165 steps vs 1.78 m timeout for vlm).",
        src: "videos/real_ep09_vlm_map.mp4",
        poster: "assets/real_frames/ep09_vlm_map.jpg",
        badge: "Real Robot · 16.4 m",
      },
      {
        id: "real_ep1",
        episode: 1,
        title: "26.1 m Longest Corridor Traverse (G1 → G4)",
        caption: "landmark (planner + map + LightNav-0) traverses 26.1 m through a propped doorway with zero collisions (1.32 m); zeroshot stalls in corridor.",
        src: "videos/real_ep01_landmark.mp4",
        poster: "assets/real_frames/ep01_landmark.jpg",
        badge: "Real Robot · 26.1 m",
      },
      {
        id: "real_ep2",
        episode: 2,
        title: "11.2 m Microkitchen Refrigerator (G4 → G6)",
        caption: "vlm_map reaches the glass-door refrigerator cleanly at 0.43 m in 117 steps (vs 145 steps for vlm, 1.98 m for zeroshot).",
        src: "videos/real_ep02_vlm_map.mp4",
        poster: "assets/real_frames/ep02_vlm_map.jpg",
        badge: "Real Robot · 11.2 m",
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
