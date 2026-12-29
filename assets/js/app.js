// ============================================================================
// Robo-Nav Project Website Interactive Controller
// ============================================================================
(function () {
  const CFG = window.ROBONAV_CONFIG;
  const DATA = window.ROBONAV_DATA;
  const GOALS = window.GOAT_GOALS || {};
  const C = window.ROBONAV_CHARTS;

  const pct = (x, d = 1) => (x == null ? "—" : (100 * x).toFixed(d) + "%");
  const fmt = (x, d = 3) => (x == null ? "—" : Number(x).toFixed(d));
  const esc = t => String(t || "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  const mLabel = key => (CFG.modelLabels && CFG.modelLabels[key]) || key;

  const MODE_META = {
    zeroshot: { label: "Zeroshot", color: "var(--zs)", badge: "" },
    landmark: { label: "Landmark (Map + Policy)", color: "var(--lm)", badge: "lm" },
    vlm: { label: "VLM Direct", color: "var(--vlm)", badge: "vlm" },
    vlm_map: { label: "VLM + Map", color: "var(--lm)", badge: "lm" },
    vlm_map_photo: { label: "VLM + Map + Photo", color: "var(--photo)", badge: "warn" },
    landmark_vlm: { label: "Landmark + VLM Driver", color: "var(--lvlm)", badge: "lvlm" },
  };

  // ---- 1. Theme Toggle ----
  const root = document.documentElement;
  const themeBtn = document.getElementById("theme-toggle");
  function setTheme(t) {
    root.setAttribute("data-theme", t);
    try { localStorage.setItem("robonav-theme", t); } catch (_) {}
    if (themeBtn) themeBtn.textContent = t === "dark" ? "☀ Light" : "☾ Dark";
  }
  let savedTheme = null;
  try { savedTheme = localStorage.getItem("robonav-theme"); } catch (_) {}
  setTheme(savedTheme || "light");
  if (themeBtn) {
    themeBtn.addEventListener("click", () => {
      setTheme(root.getAttribute("data-theme") === "dark" ? "light" : "dark");
    });
  }

  // ---- 2. Header, Anonymous Mode, Action Pills, BibTeX ----
  function initHeader() {
    document.getElementById("venue-pill").textContent = CFG.anonymousMode
      ? "Anonymous Review Submission · Double-Blind"
      : CFG.venueBadge;
    document.getElementById("paper-title").textContent = CFG.title;
    document.getElementById("paper-subtitle").textContent = CFG.subtitle;

    const authEl = document.getElementById("paper-authors");
    const affEl = document.getElementById("paper-affils");
    if (CFG.anonymousMode) {
      authEl.hidden = false;
      affEl.hidden = false;
      authEl.innerHTML = `<span class="muted">Anonymous Authors</span>`;
      affEl.innerHTML = `<span>Affiliations withheld for double-blind review</span>`;
    } else if (!CFG.showAuthors) {
      authEl.hidden = true;
      affEl.hidden = true;
    } else {
      authEl.hidden = false;
      affEl.hidden = false;
      authEl.innerHTML = CFG.authors.map(a => {
        const sup = a.affiliations && a.affiliations.length ? `<sup>${a.affiliations.join(",")}</sup>` : "";
        return a.url
          ? `<a href="${esc(a.url)}" target="_blank" rel="noopener">${esc(a.name)}${sup}</a>`
          : `<span>${esc(a.name)}${sup}</span>`;
      }).join("");
      affEl.innerHTML = CFG.affiliations.map(af => `<span><sup>${esc(af.id)}</sup>${esc(af.name)}</span>`).join("");
    }

    const pills = [
      { id: "btn-paper", url: CFG.links.paper },
      { id: "btn-arxiv", url: CFG.links.arxiv },
      { id: "btn-code", url: CFG.anonymousMode ? "" : CFG.links.code },
    ];
    pills.forEach(p => {
      const a = document.getElementById(p.id);
      if (!a) return;
      if (p.url) {
        a.hidden = false;
        a.href = p.url;
        a.target = "_blank";
        a.rel = "noopener";
      } else {
        a.hidden = true;
      }
    });

    const bibSec = document.getElementById("bibtex");
    const bibNav = document.getElementById("nav-bibtex");
    const bibBtn = document.getElementById("btn-bibtex");
    const showBib = Boolean(CFG.showBibtex);
    if (bibSec) bibSec.hidden = !showBib;
    if (bibNav) bibNav.hidden = !showBib;
    if (bibBtn) bibBtn.hidden = !showBib;

    const bibEl = document.getElementById("bibtex-code");
    if (bibEl) {
      bibEl.textContent = CFG.anonymousMode
        ? "@inproceedings{anonymous2027robonav,\n  title={Robo-Nav: Lightweight Text Landmark Maps for Long-Horizon Visual Navigation},\n  author={Anonymous},\n  year={2027}\n}"
        : CFG.bibtex;
    }
    const copyBtn = document.getElementById("copy-bibtex");
    if (copyBtn) {
      copyBtn.addEventListener("click", () => {
        if (!navigator.clipboard || !navigator.clipboard.writeText) return;
        navigator.clipboard.writeText(bibEl.textContent).then(() => {
          copyBtn.textContent = "Copied ✓";
          setTimeout(() => (copyBtn.textContent = "Copy"), 1600);
        }).catch(() => {});
      });
    }

    // Data freshness stamp in footer
    const stamp = document.getElementById("data-stamp");
    if (stamp) stamp.textContent = DATA.generated_utc;
  }

  const AVAIL_VIDEOS = new Set(DATA.available_videos || []);
  const hasVideo = path => Boolean(path && AVAIL_VIDEOS.has(path));

  // ---- 3. Hero Teaser Auto-Detection (Video if present, else Rich Live Fallback) ----
  function initTeaser() {
    const vid = document.getElementById("teaser-video");
    const vidWrap = document.getElementById("teaser-video-wrap");
    const fallback = document.getElementById("teaser-fallback");
    const draftHint = document.getElementById("teaser-draft-hint");
    if (draftHint && !CFG.draftHints) draftHint.hidden = true;

    if (vid && hasVideo(CFG.videoSlots.teaser)) {
      vid.src = CFG.videoSlots.teaser;
      vidWrap.hidden = false;
      fallback.hidden = true;
      if (draftHint) draftHint.hidden = true;
    } else {
      if (vidWrap) vidWrap.hidden = true;
      if (fallback) fallback.hidden = false;
    }
  }

  // ---- 4. Headline KPI Cards (Auto-populated from live site-data.js) ----
  function initKPIs() {
    const real = DATA.real_robot;
    const realVM = real.summary.find(x => x.mode === "vlm_map");
    const realV = real.summary.find(x => x.mode === "vlm");
    const goat = DATA.sim.goat_val_unseen.modes;
    const obj = DATA.sim.mp3d_objectnav_neon.paired.modes;
    const objMedDtg = DATA.sim.mp3d_objectnav_neon.modes.landmark_vlm.med_dtg;
    const ivla = DATA.sim.r2r_218_internvla.paired;
    const r2rA = DATA.sim.r2r_218_argon.paired;

    const all27 = real.vlm_map_all27;
    const cards = [
      {
        label: `Real Robot · ${real.n_total_trials} Trials (RGB-Only)`,
        val: pct(all27.sr_1_5),
        sub: `vlm_map all 27 routes (${all27.sr_1_5_n}/27 @1.5m) · ${pct(all27.in_view)} in view`,
        delta: `Paired O1+I1: +${((realVM.sr_1_5 - realV.sr_1_5) * 100).toFixed(1)} pts vs VLM · 8–0 vs Zeroshot (p=0.008)`,
      },
      {
        label: "GOAT-Bench · 36 Unseen Houses",
        val: pct(goat.landmark.sr),
        sub: `vs ${pct(goat.zeroshot.sr)} zeroshot · SPL ${fmt(goat.landmark.spl)} vs ${fmt(goat.zeroshot.spl)}`,
        delta: `+${((goat.landmark.sr - goat.zeroshot.sr) * 100).toFixed(1)} pts · +62% rel. SPL (p=3.5e-10)`,
      },
      {
        label: "MP3D ObjectNav · 0.1 m Radius",
        val: pct(obj.landmark_vlm.sr),
        sub: `landmark_vlm (${pct(obj.vlm_map.sr)} vlm_map) vs ${pct(obj.vlm.sr)} vlm`,
        delta: `+${((obj.landmark_vlm.sr - obj.vlm.sr) * 100).toFixed(1)} pts · median dist ${objMedDtg} m`,
      },
      {
        label: "Cross-Driver Gain · R2R-CE",
        val: `+${((r2rA.modes.landmark.sr - r2rA.modes.zeroshot.sr) * 100).toFixed(1)} / +${((ivla.modes.landmark.sr - ivla.modes.zeroshot.sr) * 100).toFixed(1)}`,
        sub: "pts paired on LightNav-0 & InternVLA-N1",
        delta: "Up to +25.0 pts on 15–20 m routes · $0.33/house map",
      },
    ];

    document.getElementById("kpi-grid").innerHTML = cards.map(c => `
      <div class="kpi">
        <span class="kpi-label">${esc(c.label)}</span>
        <span class="kpi-val">${esc(c.val)}</span>
        <span class="kpi-sub">${esc(c.sub)}</span>
        <span class="kpi-delta">${esc(c.delta)}</span>
      </div>
    `).join("");
  }

  // ---- 5. Interactive Real-Robot 52-Run Section ----
  function initRealRobot() {
    const real = DATA.real_robot;
    const sumMap = Object.fromEntries(real.summary.map(r => [r.mode, r]));

    // Summary chart
    C.groupedBars(document.getElementById("chart-real-summary"), {
      series: [
        { key: "zeroshot", label: "Zeroshot", color: "var(--zs)" },
        { key: "landmark", label: "Landmark", color: "var(--lvlm)" },
        { key: "vlm", label: "VLM Direct", color: "var(--vlm)" },
        { key: "vlm_map", label: "VLM + Map", color: "var(--lm)" },
      ],
      rows: [
        { label: "SR @ 1.0 m", values: Object.fromEntries(["zeroshot", "landmark", "vlm", "vlm_map"].map(m => [m, sumMap[m].sr_1_0])) },
        { label: "SR @ 1.5 m", values: Object.fromEntries(["zeroshot", "landmark", "vlm", "vlm_map"].map(m => [m, sumMap[m].sr_1_5])) },
        { label: "SR @ 2.0 m", values: Object.fromEntries(["zeroshot", "landmark", "vlm", "vlm_map"].map(m => [m, sumMap[m].sr_2_0])) },
        { label: "Goal in View", values: Object.fromEntries(["zeroshot", "landmark", "vlm", "vlm_map"].map(m => [m, sumMap[m].in_view])) },
      ],
      height: 255,
      showZero: true,
    });

    // Summary table
    const niceName = {
      zeroshot: "LightNav-0 (zeroshot)",
      landmark: `${mLabel("gemini-4-argon")} + Map + LightNav-0`,
      vlm: `${mLabel("gemini-4-argon")} Direct (vlm)`,
      vlm_map: `${mLabel("gemini-4-argon")} Direct + Map (vlm_map)`,
    };
    document.getElementById("tbl-real-summary").innerHTML = real.summary.map(r => `
      <tr class="${r.mode === "vlm_map" ? "highlight-row" : ""}">
        <td><strong>${esc(niceName[r.mode])}</strong></td>
        <td>${r.map ? '<span class="badge lm">Yes</span>' : '<span class="badge">No</span>'}</td>
        <td class="num">${pct(r.sr_1_0)} <span class="muted">(${r.sr_1_0_n}/${r.n})</span></td>
        <td class="num ${r.mode === "vlm_map" ? "pos" : ""}"><strong>${pct(r.sr_1_5)}</strong> <span class="muted">(${r.sr_1_5_n}/${r.n})</span></td>
        <td class="num">${pct(r.sr_2_0)} <span class="muted">(${r.sr_2_0_n}/${r.n})</span></td>
        <td class="num">${pct(r.in_view)} <span class="muted">(${r.in_view_n}/${r.n})</span></td>
        <td class="num">${r.median_dist_m.toFixed(2)} m</td>
        <td class="num">${r.avg_steps}</td>
      </tr>
    `).join("") + (real.vlm_map_all27 ? `
      <tr style="border-top:2px solid var(--rule-strong)">
        <td><strong>${esc(mLabel("gemini-4-argon"))} + Map — All 4 Chains (O1+I1+O2+I2)</strong></td>
        <td><span class="badge good">27/27</span></td>
        <td class="num"><strong>${pct(real.vlm_map_all27.sr_1_0)}</strong> <span class="muted">(${real.vlm_map_all27.sr_1_0_n}/27)</span></td>
        <td class="num pos"><strong>${pct(real.vlm_map_all27.sr_1_5)}</strong> <span class="muted">(${real.vlm_map_all27.sr_1_5_n}/27)</span></td>
        <td class="num"><strong>${pct(real.vlm_map_all27.sr_2_0)}</strong> <span class="muted">(${real.vlm_map_all27.sr_2_0_n}/27)</span></td>
        <td class="num"><strong>${pct(real.vlm_map_all27.in_view)}</strong> <span class="muted">(${real.vlm_map_all27.in_view_n}/27)</span></td>
        <td class="num">${real.vlm_map_all27.median_dist_m.toFixed(2)} m</td>
        <td class="num">${real.vlm_map_all27.avg_steps}</td>
      </tr>
    ` : "");

    // Significance table
    document.getElementById("tbl-real-sig").innerHTML = real.significance.map(s => `
      <tr>
        <td class="mono">${esc(s.a)} vs ${esc(s.b)}</td>
        <td class="num">${s["1.5m"].w}–${s["1.5m"].l} <span class="${s["1.5m"].p2 < 0.05 ? "pos" : "muted"}">(p=${s["1.5m"].p2.toFixed(4)})</span></td>
        <td class="num">${s["2.0m"].w}–${s["2.0m"].l} <span class="${s["2.0m"].p2 < 0.05 ? "pos" : "muted"}">(p=${s["2.0m"].p2.toFixed(4)})</span></td>
        <td class="num">${s.closer.w}/${s.closer.l}/${s.closer.t} <span class="${s.closer.p2 < 0.05 ? "pos" : "muted"}">(p=${s.closer.p2.toFixed(4)})</span></td>
      </tr>
    `).join("");

    // Interactive 13-route / 52-run Explorer
    let activeChain = "O1";
    let activeEp = 12; // Default to iconic 23.8 m corridor-to-lab return on I1 — switch chain cleanly
    activeChain = "I1";

    const chainBtns = document.querySelectorAll("[data-real-chain]");
    const pillsWrap = document.getElementById("real-ep-pills");
    const schematicEl = document.getElementById("real-route-schematic");
    const goalHeader = document.getElementById("real-ep-header");
    const modeCardsEl = document.getElementById("real-mode-cards");
    const traceModeSel = document.getElementById("real-trace-mode");
    const traceListEl = document.getElementById("real-trace-list");
    const realSpeedGroup = document.getElementById("real-speed-group");
    let realRate = 4;

    function renderRealExplorer() {
      const chainEps = real.episodes.filter(e => e.chain === activeChain);
      if (!chainEps.some(e => e.episode === activeEp)) activeEp = chainEps[0].episode;
      const ep = real.episodes.find(e => e.episode === activeEp);

      chainBtns.forEach(b => b.setAttribute("aria-pressed", b.dataset.realChain === activeChain));

      pillsWrap.innerHTML = chainEps.map(e => `
        <button type="button" class="route-pill" data-ep="${e.episode}" aria-pressed="${e.episode === activeEp}">
          Ep ${e.episode}: ${e.start_mark}→${e.goal_mark} (${e.route_m.toFixed(1)}m)
        </button>
      `).join("");
      pillsWrap.querySelectorAll("button").forEach(b => {
        b.addEventListener("click", () => {
          activeEp = Number(b.dataset.ep);
          if (realSpeedGroup) {
      realSpeedGroup.querySelectorAll("[data-real-r]").forEach(b => b.addEventListener("click", () => {
        realRate = Number(b.dataset.realR);
        realSpeedGroup.querySelectorAll("[data-real-r]").forEach(o => o.setAttribute("aria-pressed", o === b));
        modeCardsEl.querySelectorAll("video").forEach(v => { v.playbackRate = realRate; });
      }));
    }

    renderRealExplorer();
        });
      });

      C.realRouteSchematic(schematicEl, real.marks, real.episodes, activeEp, idx => {
        activeEp = idx;
        if (realSpeedGroup) {
      realSpeedGroup.querySelectorAll("[data-real-r]").forEach(b => b.addEventListener("click", () => {
        realRate = Number(b.dataset.realR);
        realSpeedGroup.querySelectorAll("[data-real-r]").forEach(o => o.setAttribute("aria-pressed", o === b));
        modeCardsEl.querySelectorAll("video").forEach(v => { v.playbackRate = realRate; });
      }));
    }

    renderRealExplorer();
      });

      goalHeader.innerHTML = `
        <div style="display:flex;flex-wrap:wrap;gap:0.5rem;align-items:center;justify-content:space-between">
          <div>
            <span class="badge lm">Episode ${ep.episode} · ${ep.chain}</span>
            <span class="badge">${esc(ep.start_area)} (${ep.start_mark}) → ${esc(ep.goal_area)} (${ep.goal_mark})</span>
            <span class="badge">${ep.route_m.toFixed(2)} m · ${esc(ep.bin)}</span>
            ${ep.ambiguous ? '<span class="badge warn">Ambiguous Distractors</span>' : ""}
          </div>
          <span class="mono small muted">${esc(ep.episode_id)}</span>
        </div>
        <p style="font-size:1rem;font-weight:500">Goal: “${esc(ep.goal_text)}”</p>
      `;

      // Determine best (closest) mode on this episode (supporting O2/I2 partial modes too)
      const modes = ["zeroshot", "landmark", "vlm", "vlm_map"];
      const presentModes = modes.filter(m => ep.runs[m]);
      const minDist = Math.min(...presentModes.map(m => ep.runs[m].laser_m));

      modeCardsEl.innerHTML = modes.map(m => {
        const r = ep.runs[m];
        if (!r) {
          return `
            <div class="real-mode-card" style="opacity:0.65">
              <div class="real-frame-box" style="display:grid;place-items:center;padding:1rem;text-align:center;color:var(--muted);background:var(--bg-alt)">
                <div>
                  <span class="badge">${esc(m)}</span>
                  <p class="small muted" style="margin-top:0.5rem">Scheduled for ${esc(ep.chain)} block</p>
                </div>
              </div>
              <div class="real-mode-body">
                <p class="small muted">Not yet recorded for Chain ${esc(ep.chain)} (see O1 &amp; I1 for complete 4-mode paired runs).</p>
              </div>
            </div>
          `;
        }
        const isBest = r.laser_m === minDist && r.laser_m < 90;
        const distBadge = r.sr_1_0
          ? `<span class="badge good">${r.laser_m.toFixed(2)} m (&lt;1m)</span>`
          : r.sr_1_5
            ? `<span class="badge good">${r.laser_m.toFixed(2)} m (&lt;1.5m)</span>`
            : r.sr_2_0
              ? `<span class="badge warn">${r.laser_m.toFixed(2)} m (&lt;2m)</span>`
              : `<span class="badge bad">${r.laser_m >= 90 ? "Lost (>90m)" : r.laser_m.toFixed(2) + " m"}</span>`;
        const videoCandidates = [
          r.pov_video,
          `videos/real_ep${String(ep.episode).padStart(2, "0")}_${m}.mp4`,
        ].filter(Boolean);
        const activeVid = videoCandidates.find(hasVideo);
        const expectedVid = videoCandidates[0];
        return `
          <div class="real-mode-card ${isBest ? "winner" : ""}">
            <div class="real-frame-box">
              ${activeVid
                ? `<video src="${esc(activeVid)}" poster="${esc(r.final_frame || "")}" controls muted playsinline preload="metadata"></video>`
                : r.final_frame
                  ? `<img src="${esc(r.final_frame)}" alt="Final camera view for ${esc(m)} ep ${ep.episode}" loading="lazy">`
                  : `<div style="height:100%;display:grid;place-items:center;padding:1rem;text-align:center;color:#cbd5e1;background:linear-gradient(135deg,#111827,#1e293b)">
                       <div style="display:grid;gap:0.35rem">
                         <span class="mono small" style="color:#5eead4">${esc(ep.episode_id)}</span>
                         <span class="small">${r.ended === "stop" ? "Arrived" : esc(r.ended || "Recorded")} · ${r.laser_m.toFixed(2)} m</span>
                         ${CFG.draftHints && expectedVid ? `<span class="mono" style="font-size:0.68rem;opacity:0.75">Attach: ${esc(expectedVid)}</span>` : ""}
                       </div>
                     </div>`
              }
              <div class="real-frame-overlay">
                <span class="badge ${MODE_META[m].badge}" style="backdrop-filter:blur(6px)">${esc(m)}</span>
                ${distBadge}
              </div>
            </div>
            <div class="real-mode-body">
              <div class="real-stat-row">
                ${r.steps != null ? `<span>Steps <b>${r.steps}</b></span>` : ""}
                <span>In view <b>${r.goal_in_view ? "Yes" : "No"}</b></span>
                ${r.planner_calls ? `<span>Calls <b>${r.planner_calls}</b></span>` : ""}
                ${r.cost_usd ? `<span>Cost <b>$${r.cost_usd.toFixed(2)}</b></span>` : ""}
                ${r.interventions ? `<span class="neg">Intv <b>${r.interventions}</b></span>` : ""}
              </div>
              <p class="small muted">${esc(r.notes || (r.ended ? `Ended: ${r.ended}` : "Scored via laser rangefinder."))}</p>
            </div>
          </div>
        `;
      }).join("");

      const hasAnyVid = Boolean(modeCardsEl.querySelector("video"));
      if (realSpeedGroup) realSpeedGroup.hidden = !hasAnyVid;
      modeCardsEl.querySelectorAll("video").forEach(v => {
        v.playbackRate = realRate;
        v.addEventListener("loadedmetadata", () => { v.playbackRate = realRate; });
      });

      renderTrace(ep);
    }

    function renderTrace(ep) {
      const m = traceModeSel.value;
      const r = ep.runs[m];
      if (!r || !r.trace || !r.trace.length) {
        traceListEl.innerHTML = `<p class="small muted">No VLM planner calls recorded for <code>${esc(m)}</code> on Episode ${ep.episode}.</p>`;
        return;
      }
      traceListEl.innerHTML = r.trace.map((st, idx) => {
        const actText = st.instruction
          ? `→ "${st.instruction}"`
          : `${st.action}${st.amount != null ? " " + st.amount : ""}`;
        return `
          <div class="trace-step">
            <span class="trace-idx">#${idx + 1}</span>
            <div>
              <div><strong>where_am_i:</strong> ${esc(st.where || "(no self-localization text)")}</div>
              ${st.instruction ? `<div class="small lm" style="margin-top:0.2rem">Instruction: ${esc(st.instruction)}</div>` : ""}
            </div>
            <span class="trace-act">${esc(st.instruction ? "instruct" : actText)}</span>
          </div>
        `;
      }).join("") + (r.trace_total > r.trace.length ? `<p class="small muted">Showing first ${r.trace.length} of ${r.trace_total} planner calls.</p>` : "");
    }

    chainBtns.forEach(b => b.addEventListener("click", () => {
      activeChain = b.dataset.realChain;
      if (realSpeedGroup) {
      realSpeedGroup.querySelectorAll("[data-real-r]").forEach(b => b.addEventListener("click", () => {
        realRate = Number(b.dataset.realR);
        realSpeedGroup.querySelectorAll("[data-real-r]").forEach(o => o.setAttribute("aria-pressed", o === b));
        modeCardsEl.querySelectorAll("video").forEach(v => { v.playbackRate = realRate; });
      }));
    }

    renderRealExplorer();
    }));
    traceModeSel.addEventListener("change", () => {
      const ep = real.episodes.find(e => e.episode === activeEp);
      if (ep) renderTrace(ep);
    });

    if (realSpeedGroup) {
      realSpeedGroup.querySelectorAll("[data-real-r]").forEach(b => b.addEventListener("click", () => {
        realRate = Number(b.dataset.realR);
        realSpeedGroup.querySelectorAll("[data-real-r]").forEach(o => o.setAttribute("aria-pressed", o === b));
        modeCardsEl.querySelectorAll("video").forEach(v => { v.playbackRate = realRate; });
      }));
    }

    renderRealExplorer();
  }

  // ---- 6. Interactive Topological Landmark Map Graph Explorer ----
  function initMapExplorer() {
    const samples = DATA.map_samples || [];
    if (!samples.length) return;
    const sel = document.getElementById("map-sample-select");
    const graphEl = document.getElementById("map-graph-svg");
    const detailEl = document.getElementById("map-node-detail");
    const rawEl = document.getElementById("map-raw-md");
    const viewBtns = document.querySelectorAll("[data-map-view]");
    const graphPane = document.getElementById("map-view-graph");
    const rawPane = document.getElementById("map-view-raw");

    sel.innerHTML = samples.map((m, i) =>
      `<option value="${i}">${esc(m.title)} (${m.n_nodes} landmarks, ${m.n_edges} edges)</option>`
    ).join("");

    let curMapIdx = 0;
    let curNodeIdx = null; // start in overview so full connected graph lights up immediately

    function renderMap() {
      const m = samples[curMapIdx];
      if (curNodeIdx != null && curNodeIdx >= m.nodes.length) curNodeIdx = 0;
      const resolvedEdges = C.landmarkGraph(graphEl, m, curNodeIdx, idx => {
        curNodeIdx = curNodeIdx === idx ? null : idx;
        renderMap();
      });

      rawEl.textContent = m.raw_md;

      if (curNodeIdx == null) {
        detailEl.innerHTML = `
          <div class="card" style="padding:0.9rem">
            <span class="badge lm">${esc(m.tag)}</span>
            <h4>${esc(m.title)}</h4>
            <p class="small muted">${m.n_nodes} named visual landmarks · ${m.n_edges} directed navigation edges · ${m.walk.length} walkthrough steps. Click any node in the graph to inspect its visual description and outgoing/incoming route instructions.</p>
          </div>
          ${m.edges.slice(0, 6).map(e => `
            <div class="edge-item">
              <span class="edge-route">${esc(e.from)} → ${esc(e.to)}</span>
              <span>${esc(e.instruction)}</span>
            </div>
          `).join("")}
        `;
      } else {
        const nd = m.nodes[curNodeIdx];
        const inc = resolvedEdges.filter(e => e.u === curNodeIdx || e.v === curNodeIdx);
        detailEl.innerHTML = `
          <div class="card" style="padding:0.95rem;border-color:var(--lm)">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem">
              <span class="badge lm">Landmark #${curNodeIdx + 1} / ${m.n_nodes}</span>
              <button type="button" class="route-pill" id="map-clear-node">Show all</button>
            </div>
            <h4>${esc(nd.name)}</h4>
            <p class="small">${esc(nd.desc)}</p>
          </div>
          <div class="small muted" style="font-family:var(--mono);text-transform:uppercase;letter-spacing:0.06em">
            Connected Routes (${inc.length})
          </div>
          ${inc.length ? inc.map(e => `
            <div class="edge-item">
              <span class="edge-route">${esc(e.from)} → ${esc(e.to)}</span>
              <span>${esc(e.instruction)}</span>
            </div>
          `).join("") : `<p class="small muted">Observed along the walkthrough sequence without an explicit shortcut edge. Switch to "Raw landmark_map.md" to view the full walk narrative.</p>`}
        `;
        const clr = document.getElementById("map-clear-node");
        if (clr) clr.addEventListener("click", () => { curNodeIdx = null; renderMap(); });
      }
    }

    sel.addEventListener("change", () => { curMapIdx = Number(sel.value); curNodeIdx = null; renderMap(); });
    viewBtns.forEach(b => b.addEventListener("click", () => {
      const v = b.dataset.mapView;
      viewBtns.forEach(o => o.setAttribute("aria-pressed", o === b));
      graphPane.hidden = v !== "graph";
      rawPane.hidden = v !== "raw";
    }));

    renderMap();
  }

  // ---- 7. Comprehensive 5-Tab Simulation Results Suite ----
  function initSimTabs() {
    const tabBtns = document.querySelectorAll("[data-sim-tab]");
    const panels = document.querySelectorAll("[data-sim-panel]");
    function activateSimTab(t) {
      tabBtns.forEach(o => o.setAttribute("aria-selected", o.dataset.simTab === t));
      panels.forEach(p => (p.hidden = p.dataset.simPanel !== t));
    }
    tabBtns.forEach(b => b.addEventListener("click", () => activateSimTab(b.dataset.simTab)));
    const navAbl = document.getElementById("nav-ablations");
    if (navAbl) {
      navAbl.addEventListener("click", () => activateSimTab("ablations"));
    }

    const sim = DATA.sim;
    const goat = DATA.goat_deep;

    // -- Tab 1: Cross-Benchmark Overview --
    const ovRows = [
      {
        label: "Real (1.5m)",
        sub: "52 paired",
        values: {
          no_map: DATA.real_robot.summary.find(x => x.mode === "vlm").sr_1_5,
          with_map: DATA.real_robot.summary.find(x => x.mode === "vlm_map").sr_1_5,
        },
      },
      {
        label: "GOAT-Bench",
        sub: "1,847 goals",
        values: {
          no_map: sim.goat_val_unseen.modes.zeroshot.sr,
          with_map: sim.goat_val_unseen.modes.landmark.sr,
        },
      },
      {
        label: "MP3D ObjNav",
        sub: `n=${sim.mp3d_objectnav_neon.paired.n} · 0.1m`,
        values: {
          no_map: sim.mp3d_objectnav_neon.paired.modes.vlm.sr,
          with_map: sim.mp3d_objectnav_neon.paired.modes.landmark_vlm.sr,
        },
      },
      {
        label: "RxR @2×",
        sub: "120 eps",
        values: {
          no_map: sim.rxr12_b2_argon.modes.vlm.sr,
          with_map: sim.rxr12_b2_argon.modes.vlm_map.sr,
        },
      },
      {
        label: "R2R LightNav",
        sub: `n=${sim.r2r_218_argon.paired.n}`,
        values: {
          no_map: sim.r2r_218_argon.paired.modes.zeroshot.sr,
          with_map: sim.r2r_218_argon.paired.modes.landmark.sr,
        },
      },
      {
        label: "R2R InternVLA",
        sub: `n=${sim.r2r_218_internvla.paired.n}`,
        values: {
          no_map: sim.r2r_218_internvla.paired.modes.zeroshot.sr,
          with_map: sim.r2r_218_internvla.paired.modes.landmark.sr,
        },
      },
      {
        label: "MuJoCo val_2",
        sub: "12 pairs",
        values: { no_map: 2 / 12, with_map: 8 / 12 },
      },
    ];
    C.groupedBars(document.getElementById("chart-overview-all"), {
      series: [
        { key: "no_map", label: "No Map Baseline", color: "var(--zs)" },
        { key: "with_map", label: "With Landmark Map", color: "var(--lm)" },
      ],
      rows: ovRows,
      height: 270,
      minWidth: 760,
      colWidth: 112,
    });

    // Master Summary Table
    const masterRows = [
      {
        bench: "Real Robot (myAGV + Thor)", task: "Multi-room chains (3.4–26.1 m)", pair: "vlm_map vs vlm (1.5 m)",
        n: "13 × 4 (52)", base: "23.1% / 1.78 m med", best: "61.5% / 1.29 m med", delta: "+38.4 pts", status: "Done",
      },
      {
        bench: "GOAT-Bench (HM3D val_unseen)", task: "Lifelong multi-goal (0.25 m)", pair: "landmark vs zeroshot (LightNav-0)",
        n: "360 eps (1,847)", base: "50.5% / 0.216 SPL", best: "59.3% / 0.349 SPL", delta: "+8.8 pts", status: "Done",
      },
      {
        bench: "MP3D ObjectNav (Neon)", task: "Open-search ObjectNav (0.10 m)", pair: "landmark_vlm / vlm_map vs vlm",
        n: `${sim.mp3d_objectnav_neon.paired.n} paired / 220`,
        base: `${pct(sim.mp3d_objectnav_neon.paired.modes.vlm.sr)} / ${fmt(sim.mp3d_objectnav_neon.paired.modes.vlm.spl)}`,
        best: `${pct(sim.mp3d_objectnav_neon.paired.modes.landmark_vlm.sr)} / ${fmt(sim.mp3d_objectnav_neon.paired.modes.landmark_vlm.spl)}`,
        delta: `+${((sim.mp3d_objectnav_neon.paired.modes.landmark_vlm.sr - sim.mp3d_objectnav_neon.paired.modes.vlm.sr) * 100).toFixed(1)} pts`,
        status: "Running",
      },
      {
        bench: "RxR-CE 12 m+ (Argon, 2×)", task: "Long-horizon VLN (≥12 m, 3 m)", pair: "vlm_map vs vlm",
        n: "120 / 120",
        base: `${pct(sim.rxr12_b2_argon.modes.vlm.sr)} / ${fmt(sim.rxr12_b2_argon.modes.vlm.spl)}`,
        best: `${pct(sim.rxr12_b2_argon.modes.vlm_map.sr)} / ${fmt(sim.rxr12_b2_argon.modes.vlm_map.spl)}`,
        delta: "+12.5 pts", status: "Done",
      },
      {
        bench: "RxR-CE 12 m+ (Neon, @2× / 20m+)", task: "Long-horizon VLN (≥12 m, 3 m)", pair: "vlm_map vs vlm @2× budget",
        n: "120 / 120",
        base: `${pct(sim.rxr12_s500_neon.modes.vlm.budgets["2x"].sr)} / ${fmt(sim.rxr12_s500_neon.modes.vlm.budgets["2x"].spl)}`,
        best: `${pct(sim.rxr12_s500_neon.modes.vlm_map.budgets["2x"].sr)} / ${fmt(sim.rxr12_s500_neon.modes.vlm_map.budgets["2x"].spl)}`,
        delta: `+${((sim.rxr12_s500_neon.modes.vlm_map.budgets["2x"].sr - sim.rxr12_s500_neon.modes.vlm.budgets["2x"].sr) * 100).toFixed(1)} pts`,
        status: "Done",
      },
      {
        bench: "R2R-CE 218 (LightNav-0 + Argon)", task: "Continuous VLN (MP3D, 3 m)", pair: "vlm_map / landmark vs zeroshot",
        n: `${sim.r2r_218_argon.paired.n} paired / 218`,
        base: `${pct(sim.r2r_218_argon.paired.modes.zeroshot.sr)} / ${fmt(sim.r2r_218_argon.paired.modes.zeroshot.spl)}`,
        best: `${pct(sim.r2r_218_argon.paired.modes.vlm_map.sr)} (${pct(sim.r2r_218_argon.paired.modes.landmark.sr)} lm)`,
        delta: `+${((sim.r2r_218_argon.paired.modes.landmark.sr - sim.r2r_218_argon.paired.modes.zeroshot.sr) * 100).toFixed(1)} pts`,
        status: "Partial",
      },
      {
        bench: "R2R-CE 218 (InternVLA-N1 + Neon)", task: "Driver generalization (MP3D)", pair: "landmark vs zeroshot",
        n: `${sim.r2r_218_internvla.paired.n} / 218`,
        base: `${pct(sim.r2r_218_internvla.paired.modes.zeroshot.sr)} / ${fmt(sim.r2r_218_internvla.paired.modes.zeroshot.spl)}`,
        best: `${pct(sim.r2r_218_internvla.paired.modes.landmark.sr)} / ${fmt(sim.r2r_218_internvla.paired.modes.landmark.spl)}`,
        delta: `+${((sim.r2r_218_internvla.paired.modes.landmark.sr - sim.r2r_218_internvla.paired.modes.zeroshot.sr) * 100).toFixed(1)} pts`,
        status: sim.r2r_218_internvla.paired.n >= 218 ? "Done" : "Running",
      },
      {
        bench: "R2R-CE Full val_unseen (LightNav-0)", task: "Official full split reference", pair: "zeroshot reference",
        n: "1,839 / 1,839",
        base: `${pct(sim.r2r_full_zeroshot.modes.zeroshot.sr)} / ${fmt(sim.r2r_full_zeroshot.modes.zeroshot.spl)}`,
        best: "—", delta: "Ref", status: "Done",
      },
      {
        bench: "MuJoCo ProcTHOR (val_2)", task: "Multi-room house (1.5 m)", pair: "landmark vs zeroshot (Claude)",
        n: "12 × 4 (48)", base: "16.7% (2/12)", best: "66.7% (8/12)", delta: "+50.0 pts", status: "Done",
      },
    ];
    document.getElementById("tbl-sim-master").innerHTML = masterRows.map(r => `
      <tr>
        <td><strong>${esc(r.bench)}</strong></td>
        <td class="muted">${esc(r.task)}</td>
        <td class="mono small">${esc(r.n)}</td>
        <td class="num">${esc(r.base)}</td>
        <td class="num lm"><strong>${esc(r.best)}</strong></td>
        <td class="num ${r.delta.startsWith("+") ? "pos" : "muted"}"><strong>${esc(r.delta)}</strong></td>
        <td><span class="badge ${r.status === "Done" || r.status === "98% Done" ? "good" : "warn"}">${esc(r.status)}</span></td>
      </tr>
    `).join("");

    // -- Tab 2: Driver Generalization Axis (LightNav-0 vs InternVLA-N1) --
    const lnZ = sim.r2r_218_argon.modes.zeroshot.dist_bins;
    const lnL = sim.r2r_218_argon.modes.landmark.dist_bins;
    const ivZ = sim.r2r_218_internvla.modes.zeroshot.dist_bins;
    const ivL = sim.r2r_218_internvla.modes.landmark.dist_bins;
    const findBin = (arr, lbl) => (arr.find(b => b.label === lbl) || {}).sr;
    const distLabels = ["<5 m", "5–10 m", "10–15 m", "15–20 m"];

    C.groupedBars(document.getElementById("chart-driver-lightnav"), {
      series: [
        { key: "z", label: "LightNav-0 Zeroshot", color: "var(--zs)" },
        { key: "l", label: "LightNav-0 + Map", color: "var(--lm)" },
      ],
      rows: distLabels.map(lbl => ({
        label: lbl,
        values: { z: findBin(lnZ, lbl), l: findBin(lnL, lbl) },
      })),
      height: 235,
    });

    C.groupedBars(document.getElementById("chart-driver-internvla"), {
      series: [
        { key: "z", label: "InternVLA-N1 Zeroshot", color: "var(--zs)" },
        { key: "l", label: "InternVLA-N1 + Map", color: "var(--lm)" },
      ],
      rows: distLabels.map(lbl => ({
        label: lbl,
        values: { z: findBin(ivZ, lbl), l: findBin(ivL, lbl) },
      })),
      height: 235,
    });

    document.getElementById("tbl-driver-axis").innerHTML = [
      {
        driver: "LightNav-0", planner: mLabel("gemini-4-argon"),
        n: sim.r2r_218_argon.paired.n,
        zsr: sim.r2r_218_argon.paired.modes.zeroshot.sr,
        lsr: sim.r2r_218_argon.paired.modes.landmark.sr,
        zspl: sim.r2r_218_argon.paired.modes.zeroshot.spl,
        lspl: sim.r2r_218_argon.paired.modes.landmark.spl,
        farZ: findBin(lnZ, "10–15 m"), farL: findBin(lnL, "10–15 m"),
      },
      {
        driver: "InternVLA-N1 (DualVLN)", planner: mLabel("gemini-4-neon"),
        n: sim.r2r_218_internvla.paired.n,
        zsr: sim.r2r_218_internvla.paired.modes.zeroshot.sr,
        lsr: sim.r2r_218_internvla.paired.modes.landmark.sr,
        zspl: sim.r2r_218_internvla.paired.modes.zeroshot.spl,
        lspl: sim.r2r_218_internvla.paired.modes.landmark.spl,
        farZ: findBin(ivZ, "15–20 m"), farL: findBin(ivL, "15–20 m"),
      },
    ].map(r => `
      <tr>
        <td><strong>${esc(r.driver)}</strong></td>
        <td>${esc(r.planner)}</td>
        <td class="num">${r.n}</td>
        <td class="num">${pct(r.zsr)} <span class="muted">(${fmt(r.zspl)})</span></td>
        <td class="num lm"><strong>${pct(r.lsr)}</strong> <span class="muted">(${fmt(r.lspl)})</span></td>
        <td class="num pos"><strong>+${((r.lsr - r.zsr) * 100).toFixed(1)} pts</strong></td>
        <td class="num pos">${pct(r.farZ)} → <strong>${pct(r.farL)}</strong></td>
      </tr>
    `).join("");

    // -- Tab 3: Planner Scaling & Map Variants --
    const objM = sim.mp3d_objectnav_neon.paired.modes;
    C.groupedBars(document.getElementById("chart-mp3d-objnav"), {
      series: [
        { key: "vlm", label: "vlm (No Map)", color: "var(--zs)" },
        { key: "vlm_map_photo", label: "vlm_map_photo", color: "var(--photo)" },
        { key: "vlm_map", label: "vlm_map (Text)", color: "var(--vlm)" },
        { key: "landmark_vlm", label: "landmark_vlm", color: "var(--lm)" },
      ],
      rows: [
        {
          label: "Success Rate (0.1 m)",
          sub: `n=${sim.mp3d_objectnav_neon.paired.n} paired`,
          values: { vlm: objM.vlm.sr, vlm_map_photo: objM.vlm_map_photo.sr, vlm_map: objM.vlm_map.sr, landmark_vlm: objM.landmark_vlm.sr },
        },
        {
          label: "SPL",
          sub: "path efficiency",
          values: { vlm: objM.vlm.spl, vlm_map_photo: objM.vlm_map_photo.spl, vlm_map: objM.vlm_map.spl, landmark_vlm: objM.landmark_vlm.spl },
        },
      ],
      height: 245,
    });

    const rxrA = sim.rxr12_b2_argon.modes;
    const rxrN = sim.rxr12_s500_neon.modes;
    const rxrHP = sim.rxr12_s500_hydrogen && sim.rxr12_s500_hydrogen.paired;
    const rxrRows = [
      { label: "Argon @ 2×", sub: "120 eps", values: { vlm: rxrA.vlm.sr, vlm_map: rxrA.vlm_map.sr, landmark_vlm: rxrA.landmark_vlm.sr } },
      { label: "Neon @ 2×", sub: "120 eps", values: { vlm: rxrN.vlm.budgets["2x"].sr, vlm_map: rxrN.vlm_map.budgets["2x"].sr, landmark_vlm: rxrN.landmark_vlm.budgets["2x"].sr } },
      { label: "Neon @ 500s", sub: "120 eps", values: { vlm: rxrN.vlm.sr, vlm_map: rxrN.vlm_map.sr, landmark_vlm: rxrN.landmark_vlm.sr } },
      {
        label: "Neon 20m+",
        sub: "n=23 longest",
        values: {
          vlm: findBin(rxrN.vlm.dist_bins, "20+ m"),
          vlm_map: findBin(rxrN.vlm_map.dist_bins, "20+ m"),
          landmark_vlm: findBin(rxrN.landmark_vlm.dist_bins, "20+ m"),
        },
      },
    ];
    if (rxrHP && rxrHP.modes && rxrHP.modes.vlm && rxrHP.modes.vlm_map) {
      rxrRows.push({
        label: "Hydrogen",
        sub: `n=${rxrHP.n} paired`,
        values: { vlm: rxrHP.modes.vlm.sr, vlm_map: rxrHP.modes.vlm_map.sr, landmark_vlm: rxrHP.modes.landmark_vlm.sr },
      });
    }
    C.groupedBars(document.getElementById("chart-rxr-planners"), {
      series: [
        { key: "vlm", label: "vlm (No Map)", color: "var(--zs)" },
        { key: "vlm_map", label: "vlm_map (Text Map)", color: "var(--lm)" },
        { key: "landmark_vlm", label: "landmark_vlm", color: "var(--lvlm)" },
      ],
      rows: rxrRows,
      height: 245,
      minWidth: 460,
      colWidth: 96,
    });

    // Planner tier table on R2R-CE 218
    const plannerRows = [
      {
        tier: `${mLabel("gemini-4-hydrogen")} (Fast / Cheap)`,
        run: sim.r2r_218_hydrogen, status: `${sim.r2r_218_hydrogen.paired.n}/218 paired`,
      },
      {
        tier: `${mLabel("gemini-4-argon")} (--floors)`,
        run: sim.r2r_218_argon, status: `${sim.r2r_218_argon.paired.n}/218 paired`,
      },
      {
        tier: `${mLabel("gemini-4-argon")} (No-Floors Ablation)`,
        run: sim.r2r_218_nofloors, status: `${sim.r2r_218_nofloors.paired.n}/218 running`,
      },
      {
        tier: `${mLabel("gemini-4-neon")} (Fast Frontier)`,
        run: sim.r2r_218_neon, status: `${sim.r2r_218_neon.paired.n}/218 early`,
      },
    ];
    document.getElementById("tbl-planner-tiers").innerHTML = plannerRows.map(p => {
      const pm = p.run.paired.modes;
      const d = pm.vlm_map && pm.vlm ? (pm.vlm_map.sr - pm.vlm.sr) * 100 : null;
      return `
        <tr>
          <td><strong>${esc(p.tier)}</strong></td>
          <td class="mono small">${esc(p.status)}</td>
          <td class="num">${pm.vlm ? pct(pm.vlm.sr) + " / " + fmt(pm.vlm.spl) : "—"}</td>
          <td class="num lm"><strong>${pm.vlm_map ? pct(pm.vlm_map.sr) + " / " + fmt(pm.vlm_map.spl) : "—"}</strong></td>
          <td class="num">${pm.landmark_vlm ? pct(pm.landmark_vlm.sr) + " / " + fmt(pm.landmark_vlm.spl) : (pm.landmark ? pct(pm.landmark.sr) + " (lm)" : "—")}</td>
          <td class="num ${d != null && d >= 0 ? "pos" : "muted"}">${d != null ? (d >= 0 ? "+" : "") + d.toFixed(1) + " pts" : "—"}</td>
        </tr>
      `;
    }).join("");

    // -- Tab 4: GOAT-Bench Deep Dive & Failures --
    C.groupedBars(document.getElementById("chart-goat-type"), {
      series: [
        { key: "z", label: "Zeroshot", color: "var(--zs)" },
        { key: "l", label: "Landmark", color: "var(--lm)" },
      ],
      rows: goat.by_type.map(r => ({ label: r.label, sub: `n=${r.n}`, values: { z: r.z_sr, l: r.l_sr } })),
      height: 225,
    });

    C.groupedBars(document.getElementById("chart-goat-dist"), {
      series: [
        { key: "z", label: "Zeroshot", color: "var(--zs)" },
        { key: "l", label: "Landmark", color: "var(--lm)" },
      ],
      rows: goat.by_distance.map(r => ({ label: r.label, sub: `n=${r.l_n}`, values: { z: r.z_sr, l: r.l_sr } })),
      height: 225,
    });

    // Difficulty slices from difficulty_all.json
    const ds = goat.difficulty_slices;
    if (ds && ds.doorways) {
      C.groupedBars(document.getElementById("chart-goat-doors"), {
        series: [
          { key: "z", label: "Zeroshot", color: "var(--zs)" },
          { key: "l", label: "Landmark", color: "var(--lm)" },
        ],
        rows: ds.doorways.map(r => ({ label: r.label + " doors", sub: `n=${r.l_n}`, values: { z: r.z_sr, l: r.l_sr } })),
        height: 220,
      });
    }
    if (ds && ds.visible_start && ds.floor_change) {
      const comb = [...ds.visible_start, ...ds.floor_change];
      C.groupedBars(document.getElementById("chart-goat-vis-floor"), {
        series: [
          { key: "z", label: "Zeroshot", color: "var(--zs)" },
          { key: "l", label: "Landmark", color: "var(--lm)" },
        ],
        rows: comb.map(r => ({
          label: r.label.replace(" at start", "").replace("Different", "Diff."),
          sub: `n=${r.l_n}`,
          values: { z: r.z_sr, l: r.l_sr },
        })),
        height: 220,
      });
    }

    // Radii table
    document.getElementById("tbl-goat-radii").innerHTML = goat.radii.map(r => `
      <tr>
        <td class="mono">${r.radius_m} m ${r.radius_m === 0.25 ? '<span class="muted">(official)</span>' : ""}</td>
        <td class="num lm"><strong>${pct(r.l_sr)}</strong></td>
        <td class="num">${pct(r.z_sr)}</td>
        <td class="num pos">+${((r.l_sr - r.z_sr) * 100).toFixed(1)}</td>
      </tr>
    `).join("");

    // Wrong-arrived table
    const waCauses = {
      "0.25–0.5 m": "Barely missed 0.25 m threshold",
      "0.5–1 m": 'Stopped "within ~1 m" per initial arrive prompt',
      "1–3 m": "Mixed overshoot / adjacent furniture",
      "3 m+": "Wrong instance (e.g. wrong mirror) or wrong room",
    };
    document.getElementById("tbl-goat-wrong").innerHTML = Object.entries(goat.wrong_arrived).map(([k, v]) => `
      <tr>
        <td class="mono">${esc(k)}</td>
        <td class="num">${v}</td>
        <td class="muted">${esc(waCauses[k] || "")}</td>
      </tr>
    `).join("");

    // 36-House Dumbbell + Sortable Table
    const jumpToHouse = sc => {
      if (window.__goGoatHouse) {
        window.__goGoatHouse(sc);
        document.getElementById("explorer").scrollIntoView({ behavior: "smooth" });
      }
    };
    C.sceneDumbbell(document.getElementById("chart-goat-scenes"), goat.scenes, jumpToHouse);

    const scTable = document.getElementById("tbl-goat-scenes");
    const S = goat.scenes.map(s => ({ ...s, d: s.lsr - s.zsr }));
    let sortK = "d", asc = false;
    function renderSceneTable() {
      const rows = [...S].sort((a, b) => (a[sortK] < b[sortK] ? -1 : a[sortK] > b[sortK] ? 1 : 0) * (asc ? 1 : -1));
      scTable.tBodies[0].innerHTML = rows.map(r => `
        <tr class="clickable" data-scene="${esc(r.scene)}">
          <td class="mono">${esc(r.scene)}</td>
          <td class="num">${r.subtasks}</td>
          <td class="num">${r.landmarks}</td>
          <td class="num">${pct(r.zsr)}</td>
          <td class="num lm"><strong>${pct(r.lsr)}</strong></td>
          <td class="num ${r.d >= 0 ? "pos" : "neg"}">${r.d >= 0 ? "+" : ""}${(100 * r.d).toFixed(1)}</td>
          <td class="num">${r.lspl.toFixed(3)}</td>
          <td class="wrap-cell muted">${r.cats.map(c => `${esc(c[0])} (${c[1]})`).join(", ")}</td>
        </tr>
      `).join("");
      scTable.querySelectorAll("th").forEach(th => th.removeAttribute("aria-sort"));
      const actTh = scTable.querySelector(`button[data-k="${sortK}"]`);
      if (actTh) actTh.parentElement.setAttribute("aria-sort", asc ? "ascending" : "descending");
    }
    scTable.querySelectorAll("th button").forEach(b => b.addEventListener("click", () => {
      const k = b.dataset.k;
      asc = sortK === k ? !asc : k === "scene";
      sortK = k;
      renderSceneTable();
    }));
    scTable.tBodies[0].addEventListener("click", ev => {
      const tr = ev.target.closest("tr[data-scene]");
      if (tr) jumpToHouse(tr.dataset.scene);
    });
    renderSceneTable();

    // -- Tab 5: Dedicated Ablation Studies --
    const abl = DATA.ablations;
    if (abl) {
      // A. GOAT Controller Fixes
      const gc = abl.goat_controller;
      C.groupedBars(document.getElementById("chart-abl-controller"), {
        series: [
          { key: "sr", label: "SR", color: "var(--lm)" },
          { key: "spl", label: "SPL", color: "var(--vlm)" },
        ],
        rows: [
          { label: "vlm", values: { sr: gc[0].sr, spl: gc[0].spl } },
          { label: "vlm_map", values: { sr: gc[1].sr, spl: gc[1].spl } },
          { label: "lm_vlm", values: { sr: gc[2].sr, spl: gc[2].spl } },
          { label: "+fixes", values: { sr: gc[3].sr, spl: gc[3].spl } },
          { label: "+approach", values: { sr: gc[4].sr, spl: gc[4].spl } },
        ],
        height: 210,
        minWidth: 420,
        colWidth: 84,
      });
      document.getElementById("tbl-abl-controller").innerHTML = gc.map((r, i) => `
        <tr class="${i === 3 ? "highlight-row" : ""}">
          <td><strong>${esc(r.label)}</strong><br><span class="muted" style="font-size:0.75rem">${esc(r.note)}</span></td>
          <td class="num">${pct(r.sr)}</td>
          <td class="num">${fmt(r.spl)}</td>
          <td class="num">$${Number(r.cost || 0).toFixed(2)}</td>
        </tr>
      `).join("");

      // B. Call-Budget Ablation
      document.getElementById("tbl-abl-budget").innerHTML = abl.call_budget.rows.map((r, i) => `
        <tr class="${i === 3 ? "highlight-row" : ""}">
          <td><strong>${esc(r.label)}</strong></td>
          <td class="num">${pct(r.sr)}</td>
          <td class="num ${i === 3 ? "pos" : ""}">${fmt(r.spl)}</td>
          <td class="num ${i === 3 ? "pos" : ""}">${r.far5 ? `<strong>${r.far5[0]}/${r.far5[1]}</strong>` : "—"}</td>
          <td class="num">$${Number(r.cost || 0).toFixed(2)}</td>
        </tr>
      `).join("");

      // C. Paired Floor-Tag Ablation
      document.getElementById("tbl-abl-floors").innerHTML = abl.r2r_floors_paired.map(r => {
        const d = (r.floors_sr - r.nofloors_sr) * 100;
        return `
          <tr>
            <td class="mono"><strong>${esc(r.mode)}</strong></td>
            <td class="num">${r.n}</td>
            <td class="num">${pct(r.floors_sr)}<br><span class="muted small">(${fmt(r.floors_spl)})</span></td>
            <td class="num">${pct(r.nofloors_sr)}<br><span class="muted small">(${fmt(r.nofloors_spl)})</span></td>
            <td class="num ${d >= 0 ? "pos" : "neg"}">${d >= 0 ? "+" : ""}${d.toFixed(1)} pts</td>
          </tr>
        `;
      }).join("");

      // D. GOAT 10m+ far10_b2
      const f10 = abl.goat_far10;
      const f10Order = ["vlm_map", "landmark_vlm", "vlm", "landmark"].filter(m => f10.modes[m]);
      document.getElementById("tbl-abl-far10").innerHTML = f10Order.map(m => {
        const r = f10.modes[m];
        return `
          <tr class="${m === "vlm_map" ? "highlight-row" : ""}">
            <td class="mono"><strong>${esc(m)}</strong></td>
            <td class="num">${r.n_sub}</td>
            <td class="num ${m === "vlm_map" ? "pos" : ""}"><strong>${pct(r.sr)}</strong></td>
            <td class="num">${fmt(r.spl)}</td>
            <td class="num">${r.med_dtg != null ? r.med_dtg.toFixed(2) + " m" : "—"}</td>
            <td class="num">$${Number(r.cost_usd || 0).toFixed(2)}</td>
          </tr>
        `;
      }).join("");
      document.getElementById("note-abl-far10").innerHTML =
        `Paired sign test (<code>vlm_map</code> vs. <code>vlm</code>, n=${f10.paired_n}): <strong>${f10.vlm_map_only}–${f10.vlm_only}</strong> (<em>p</em> = ${f10.p_value.toFixed(4)}). Tight 2× budget + 0.25 m radius causes 60–70% of runs to hit the step limit, yet <code>vlm_map</code> cuts median final distance in half (<strong>${f10.modes.vlm.med_dtg.toFixed(2)} m → ${f10.modes.vlm_map.med_dtg.toFixed(2)} m</strong>).`;

      // E. Map Modality (MP3D ObjectNav paired)
      const objFull = sim.mp3d_objectnav_neon;
      const objPairedN = objFull.paired.n;
      document.getElementById("badge-abl-photo").textContent = `n=${objPairedN} paired`;
      document.getElementById("tbl-abl-photo").innerHTML = ["landmark_vlm", "vlm_map", "vlm_map_photo", "vlm"].map(m => {
        const pm = objFull.paired.modes[m];
        const raw = objFull.modes[m];
        return `
          <tr class="${m === "landmark_vlm" || m === "vlm_map" ? "highlight-row" : ""}">
            <td class="mono"><strong>${esc(m)}</strong></td>
            <td class="num">${objPairedN}</td>
            <td class="num ${m !== "vlm" ? "lm" : ""}"><strong>${pct(pm.sr)}</strong></td>
            <td class="num">${fmt(pm.spl)}</td>
            <td class="num">${raw.med_dtg != null ? raw.med_dtg.toFixed(2) + " m" : "—"}</td>
          </tr>
        `;
      }).join("");

      // F. MuJoCo 2x2 Annotator x Planner Cross-Ablation
      const mx = abl.mujoco_cross.matrix;
      C.groupedBars(document.getElementById("chart-abl-cross"), {
        series: [{ key: "sr", label: "Success Rate", color: "var(--lm)" }],
        rows: mx.map(r => ({
          label: `${r.planner} plan`,
          sub: `${r.annotator} map (${r.ok}/${r.n})`,
          values: { sr: r.n ? r.ok / r.n : 0 },
        })),
        height: 225,
        minWidth: 460,
        colWidth: 118,
        showZero: true,
      });
      document.getElementById("tbl-abl-cross").innerHTML = mx.map((r, i) => `
        <tr class="${i < 2 ? "highlight-row" : ""}">
          <td><strong>${esc(r.planner)}</strong></td>
          <td>${esc(r.annotator)}</td>
          <td class="num ${i < 2 ? "pos" : "muted"}"><strong>${r.ok}/${r.n} (${pct(r.n ? r.ok / r.n : 0, 0)})</strong></td>
          <td class="muted">${esc(r.note)}</td>
        </tr>
      `).join("");
      document.getElementById("tbl-abl-unstick").innerHTML = abl.mujoco_cross.unstick.map(r => `
        <tr>
          <td class="mono">${esc(r.mode)}</td>
          <td class="num"><strong>${r.ok}/${r.n} (${pct(r.n ? r.ok / r.n : 0, 0)})</strong></td>
          <td class="num">${r.med_time_s} s</td>
        </tr>
      `).join("");
    }

    // -- Tab 6: Localization & MuJoCo --
    const locSorted = [...DATA.localization].sort((a, b) => b.room_acc - a.room_acc);
    C.horizontalBars(document.getElementById("chart-loc"), locSorted);
    document.getElementById("tbl-loc").innerHTML = locSorted.map(r => `
      <tr class="${r.room_acc >= 0.99 ? "highlight-row" : ""}">
        <td class="mono">${esc(r.method)}</td>
        <td><span class="badge ${r.look_around ? "lm" : ""}">${r.look_around ? "8-view" : "1-view"}</span></td>
        <td class="num"><strong>${pct(r.room_acc, 0)}</strong></td>
        <td class="num">${r.pos_median_m != null ? r.pos_median_m.toFixed(2) + " m" : "—"}</td>
        <td class="num">${r.pos_within_1m != null ? pct(r.pos_within_1m, 0) : "—"}</td>
        <td class="num">${r.yaw_median_deg != null ? r.yaw_median_deg.toFixed(1) + "°" : "—"}</td>
      </tr>
    `).join("");

    document.getElementById("tbl-mujoco").innerHTML = DATA.mujoco.modes.map(m => `
      <tr class="${m.mode === "landmark" ? "highlight-row" : ""}">
        <td class="mono">${esc(m.mode)}</td>
        <td>${esc(m.planner)}</td>
        <td class="num lm"><strong>${m.ok}/${m.n} (${pct(m.ok / m.n, 0)})</strong></td>
        <td class="num">${m.ok_clean}/${m.n_clean} (${pct(m.ok_clean / m.n_clean, 0)})</td>
        <td class="num">${m.med_final_m.toFixed(2)} m</td>
        <td class="num">${m.med_time_s.toFixed(1)} s</td>
      </tr>
    `).join("");
  }

  // ---- 8. Video Showcase Gallery (Live Real-Robot POV Rollouts & Sim Tours) ----
  function initVideoGallery() {
    const tabBtns = document.querySelectorAll("[data-vid-tab]");
    const grid = document.getElementById("video-gallery-grid");
    const speedGroup = document.getElementById("vid-speed-group");
    let activeTab = "real";
    let realVidRate = 4;

    function renderCards(list) {
      const rate = activeTab === "real" ? realVidRate : 1;
      if (speedGroup) speedGroup.hidden = activeTab !== "real";
      grid.innerHTML = list.map(v => {
        const live = hasVideo(v.src);
        return `
        <div class="video-card">
          <div class="video-stage">
            ${live
              ? `<video src="${esc(v.src)}" poster="${esc(v.poster || "")}" controls muted playsinline preload="metadata"></video>`
              : `<img src="${esc(v.poster || "")}" alt="${esc(v.title)}">
                 <div class="video-placeholder-note">
                   <span>${esc(v.badge || "Video slot")}</span>
                   ${CFG.draftHints ? `<span>Attach: <code>${esc(v.src)}</code></span>` : `<span>Video coming soon</span>`}
                 </div>`
            }
          </div>
          <div class="video-card-body">
            <div style="display:flex;justify-content:space-between;gap:0.5rem;align-items:center">
              <span class="badge ${live ? "good" : "lm"}">${esc(live ? v.badge : (v.badge || "Demo"))}</span>
            </div>
            <h4>${esc(v.title)}</h4>
            <p class="small muted">${esc(v.caption)}</p>
          </div>
        </div>
      `;
      }).join("");
      grid.querySelectorAll("video").forEach(v => {
        v.playbackRate = rate;
        v.addEventListener("loadedmetadata", () => { v.playbackRate = rate; });
      });
    }

    if (speedGroup) {
      speedGroup.querySelectorAll("[data-vr]").forEach(b => b.addEventListener("click", () => {
        realVidRate = Number(b.dataset.vr);
        speedGroup.querySelectorAll("[data-vr]").forEach(o => o.setAttribute("aria-pressed", o === b));
        if (activeTab === "real") {
          grid.querySelectorAll("video").forEach(v => { v.playbackRate = realVidRate; });
        }
      }));
    }

    tabBtns.forEach(b => b.addEventListener("click", () => {
      activeTab = b.dataset.vidTab;
      tabBtns.forEach(o => o.setAttribute("aria-pressed", o === b));
      renderCards(activeTab === "real" ? CFG.videoSlots.realRollouts : CFG.videoSlots.simRollouts);
    }));
    renderCards(CFG.videoSlots.realRollouts);
  }

  // ---- 9. 36-House Interactive GOAT-Bench Explorer ----
  function initGoatExplorer() {
    const scenes = DATA.goat_deep.scenes;
    const SC = Object.fromEntries(scenes.map(s => [s.scene, s]));
    const order = [...scenes].sort((a, b) => a.scene.localeCompare(b.scene, "en", { sensitivity: "base" })).map(s => s.scene);

    const sel = document.getElementById("x-house");
    const q = document.getElementById("x-q");
    const vid = document.getElementById("x-video");
    const epsEl = document.getElementById("x-eps");
    const left = document.getElementById("x-left");
    const stats = document.getElementById("x-stats");

    let filt = "all", rate = 1;
    sel.innerHTML = `<option value="*">All 36 houses (360 episodes · 2,669 goals)</option>` +
      order.map(s => `<option value="${s}">${s}  (${Math.round(SC[s].zsr * 100)}% → ${Math.round(SC[s].lsr * 100)}%)</option>`).join("");

    const TYPES = { o: "object", d: "description", i: "image" };
    const mk = (v, who) => v == null
      ? `<span class="na" title="${who}: skipped">${who} –</span>`
      : v
        ? `<span class="y" title="${who}: reached">${who} ✓</span>`
        : `<span class="n" title="${who}: missed">${who} ✗</span>`;

    function keep(g, re) {
      const [t, c, x, l, z] = g;
      if (filt === "lz" && !(l === 1 && z === 0)) return false;
      if (filt === "zl" && !(l === 0 && z === 1)) return false;
      if ("odi".includes(filt) && filt !== "all" && t !== filt) return false;
      return !re || re.test(c) || (x && re.test(x));
    }
    function hl(t, re) { t = esc(t); return re ? t.replace(re, m => `<mark>${m}</mark>`) : t; }

    function show() {
      const s = sel.value, all = s === "*", term = q.value.trim();
      const re = term ? new RegExp(term.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"), "gi") : null;
      const reT = re && new RegExp(re.source, "i");
      left.hidden = all;
      document.getElementById("x-body").style.gridTemplateColumns = all ? "1fr" : "";

      if (!all) {
        const r = SC[s];
        const src = `videos/tour_${s}.mp4`;
        if (!vid.src.endsWith(src)) {
          vid.src = src;
          vid.poster = `assets/posters/${s}.jpg`;
        }
        vid.playbackRate = rate;
        stats.innerHTML = `
          <span><b>${r.landmarks}</b> landmarks</span>
          <span><b>${r.subtasks}</b> text goals</span>
          <span>zeroshot <b>${pct(r.zsr)}</b></span>
          <span>landmark <b class="lm">${pct(r.lsr)}</b></span>
          <span>SPL <b>${r.lspl.toFixed(3)}</b></span>
        `;
      } else {
        vid.pause();
      }

      const houses = all ? order : [s];
      let shown = 0, html = "";
      for (const h of houses) {
        for (const e of (GOALS[h] || [])) {
          const items = e.s.map((g, k) => [g, k]).filter(([g]) => keep(g, reT));
          if (!items.length) continue;
          shown += items.length;
          const txt = e.s.filter(g => g[3] != null);
          const nl = txt.filter(g => g[3]).length;
          const nz = txt.filter(g => g[4]).length;
          html += `<div class="ep-card"><h4><span>Episode ${e.ep}${all ? ` · <span class="mono">${h}</span>` : ""}</span>` +
            `<span class="sc">${e.s.length} goals · L ${nl}/${txt.length} · Z ${nz}/${txt.length}</span></h4><ol>` +
            items.map(([[t, c, x, l, z], k]) => `<li value="${k + 1}"><div class="g-row${t === "i" ? " skip" : ""}"><span class="g-text"><span class="g-tag ${t}">${TYPES[t]}</span>${
              t === "o" ? `Find the ${hl(c, re)}.` : t === "i" ? `Photo of a ${hl(c, re)}` : `<strong>${hl(c, re)}</strong><span class="g-desc">${hl(x, re)}</span>`
            }</span><span class="g-res">${mk(l, "L")}${mk(z, "Z")}</span></div></li>`).join("") +
            `</ol></div>`;
        }
      }
      epsEl.innerHTML = (term || filt !== "all" ? `<p class="small muted">${shown} matching goal${shown === 1 ? "" : "s"}</p>` : "") +
        (html || `<p class="small muted">No goals match this filter.</p>`);
    }

    function go(s) { sel.value = s; show(); }
    window.__goGoatHouse = go;

    sel.addEventListener("change", show);
    q.addEventListener("input", show);
    document.getElementById("x-prev").onclick = () => {
      const i = order.indexOf(sel.value);
      go(order[(i < 0 ? 0 : (i - 1 + order.length) % order.length)]);
    };
    document.getElementById("x-next").onclick = () => {
      const i = order.indexOf(sel.value);
      go(order[(i < 0 ? 0 : (i + 1) % order.length)]);
    };
    document.querySelectorAll("[data-f]").forEach(b => b.onclick = () => {
      filt = b.dataset.f;
      document.querySelectorAll("[data-f]").forEach(o => o.setAttribute("aria-pressed", o === b));
      show();
    });
    document.querySelectorAll("[data-r]").forEach(b => b.onclick = () => {
      rate = Number(b.dataset.r);
      vid.playbackRate = rate;
      document.querySelectorAll("[data-r]").forEach(o => o.setAttribute("aria-pressed", o === b));
    });
    vid.addEventListener("loadedmetadata", () => { vid.playbackRate = rate; });

    go("4ok3usBNeis");
  }

  // Boot all modules
  initHeader();
  initTeaser();
  initKPIs();
  initRealRobot();
  initMapExplorer();
  initSimTabs();
  initVideoGallery();
  initGoatExplorer();
})();
