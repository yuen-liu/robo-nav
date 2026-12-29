# Robo-Nav Paper Project Website (GitHub Pages)

Static, zero-build academic project page modeled after [vgg-t.github.io](https://vgg-t.github.io/) with live data generated from the `robo-nav` cloudtop simulation suites and 52-run physical robot evaluation.

## Preview Locally
```bash
cd ~/robonav/robo-nav-website
python3 -m http.server 8080
```
Open `http://bridgetliugpu.c.googlers.com:8080` (or `http://localhost:8080`).

## Refresh Metrics After New Sim or Physical Runs
Whenever active simulation runs finish or new physical runs are added, regenerate `assets/js/site-data.js` and `assets/js/goat-goals.js` in one command:
```bash
python3 scripts/build_site_data.py \
  --robonav ~/Desktop/robo-nav \
  --real-dir /path/to/tm4_real \
  --site-dir .
```

## Customize Before Submission / Public Launch (`assets/js/site-config.js`)
1. **Double-blind review:** set `anonymousMode: true` to hide author names, affiliations, and GitHub links automatically.
2. **Video hints:** once videos are attached (see `videos/README.md`), set `draftHints: false`.
3. **Model display names & Google PubApprove check (CRITICAL):**
   - Do **not** push to a **public** GitHub repository until cleared via `go/pubapprove`.
   - Review `modelLabels` in `assets/js/site-config.js` so internal/preview model names match approved external names.
   - Review real-robot goal text / `landmark_map.md` (e.g., lab/office landmark names) and real-robot final frames (`assets/real_frames/`) before public release.

## Deploying to GitHub Pages (`https://<paper-name>.github.io/`)
1. Create a dedicated GitHub organization (e.g. `robo-nav` or an anonymous review org) and a repo named `<org>.github.io`.
2. Push this directory to `main`:
   ```bash
   git init -b main
   git add .
   git commit -m "Initial Robo-Nav project page"
   git remote add origin git@github.com:<org>/<org>.github.io.git
   git push -u origin main
   ```
3. In GitHub **Settings → Pages**, set Source = **Deploy from a branch** (`main` / `/ (root)`). The included `.nojekyll` file ensures all assets serve directly.
