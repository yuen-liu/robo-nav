# Dropping Videos into `videos/`

All 36 HM3D walkthrough tour videos (`tour_<scene>.mp4`) are already bundled here (~97 MB total).

To attach additional videos later, drop compressed H.264 `.mp4` files using these exact names — the site auto-detects them with zero HTML edits:

| Filename | Where it appears |
|---|---|
| `videos/teaser.mp4` | Replaces the Hero Teaser visual banner automatically |
| `videos/real_ep01_landmark.mp4` | Real Robot Gallery + Episode 1 (`landmark` card) |
| `videos/real_ep02_vlm_map.mp4` | Real Robot Gallery + Episode 2 (`vlm_map` card) |
| `videos/real_ep09_vlm_map.mp4` | Real Robot Gallery + Episode 9 (`vlm_map` card) |
| `videos/real_ep12_vlm_map.mp4` | Real Robot Gallery + Episode 12 (`vlm_map` card) |
| `videos/real_epXX_<mode>.mp4` | Any `O1`/`I1` card in the real-robot explorer (`XX` = `00`..`12`, `<mode>` = `zeroshot`, `landmark`, `vlm`, `vlm_map`) |
| `videos/O2_1_R1-G3.mp4` … `videos/I2_7_G1-R1.mp4` | Matches the `pov_video` column of your TM4 `vlm_map 12/23, 12/28` sheet — drop straight in without renaming! |
| `videos/mujoco_val2_comparison.mp4` | Sim Demos gallery (MuJoCo ProcTHOR card) |

> **Note:** After dropping new `.mp4` files into `videos/`, re-run `python3 scripts/build_site_data.py` so `assets/js/site-data.js` updates `available_videos` (this keeps the live site at **zero** HTTP 404 console errors).

### Recommended GitHub Pages Compression (`ffmpeg`)
Keep individual clips under ~15 MB (GitHub hard limit is 100 MB/file, soft repo limit ~1 GB):

```bash
ffmpeg -i input.mp4 -vcodec libx264 -pix_fmt yuv420p -crf 26 -preset slow \
  -vf "scale='min(1280,iw)':-2" -movflags +faststart -an output.mp4
```
