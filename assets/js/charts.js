// ============================================================================
// Responsive inline SVG charts & interactive schematics for Robo-Nav
// ============================================================================
(function () {
  const NS = "http://www.w3.org/2000/svg";

  function el(tag, attrs, parent, text) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }

  /**
   * Multi-series grouped bar chart (0..100%).
   * series: [{ key, label, color }]
   * rows: [{ label, sub?, values: { [key]: number (0..1) } }]
   */
  function groupedBars(container, { series, rows, height = 245, minWidth = 360, colWidth = 104, showZero = false }) {
    container.innerHTML = "";
    const minPerCol = Math.max(colWidth, series.length * 26 + 44);
    const W = Math.max(minWidth, rows.length * minPerCol + 64);
    const H = height, L = 40, B = 46, T = 22, R = 16;
    const s = el("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%", style: `min-width:${Math.min(W, 680)}px`, role: "img" }, container);
    const y = v => T + (H - T - B) * (1 - v);

    for (const g of [0, 0.25, 0.5, 0.75, 1]) {
      el("line", { x1: L, x2: W - R, y1: y(g), y2: y(g), stroke: "var(--rule)", "stroke-width": 1 }, s);
      el("text", { x: L - 6, y: y(g) + 4, "text-anchor": "end" }, s, Math.round(g * 100) + "%");
    }

    const cw = (W - L - R) / rows.length;
    const gap = 3;
    const bw = Math.min(26, (cw * 0.76 - gap * (series.length - 1)) / series.length);
    const groupW = bw * series.length + gap * (series.length - 1);

    rows.forEach((r, i) => {
      const cx = L + cw * (i + 0.5);
      const x0 = cx - groupW / 2;
      series.forEach((ser, j) => {
        const val = r.values[ser.key];
        if (val == null) return;
        const x = x0 + j * (bw + gap);
        const h = Math.max(val > 0 ? 2 : 0, y(0) - y(val));
        el("rect", {
          x, y: y(val), width: bw, height: h, fill: ser.color, rx: 2.5,
        }, s);
        if (val > 0 || showZero) {
          el("text", {
            x: x + bw / 2,
            y: y(val) - 5,
            "text-anchor": "middle",
            class: j === series.length - 1 ? "val-lab" : "",
          }, s, (val * 100).toFixed(val * 100 < 10 && val > 0 ? 1 : 0));
        }
      });
      el("text", { x: cx, y: H - B + 16, "text-anchor": "middle", class: "lab" }, s, r.label);
      if (r.sub) {
        el("text", { x: cx, y: H - B + 31, "text-anchor": "middle" }, s, r.sub);
      }
    });
  }

  /**
   * Per-scene dumbbell chart (GOAT-Bench 36 houses).
   */
  function sceneDumbbell(container, scenes, onSelect) {
    container.innerHTML = "";
    const rows = [...scenes].map(s => ({ ...s, d: s.lsr - s.zsr })).sort((a, b) => b.d - a.d);
    const rh = 18, T = 24, B = 10, L = 108, R = 48, W = 680, H = T + rows.length * rh + B;
    const s = el("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%", style: "min-width:520px", role: "img" }, container);
    const x = v => L + (W - L - R) * v;

    for (const g of [0, 0.25, 0.5, 0.75, 1]) {
      el("line", { x1: x(g), x2: x(g), y1: T - 6, y2: H - B, stroke: "var(--rule)" }, s);
      el("text", { x: x(g), y: T - 10, "text-anchor": "middle" }, s, Math.round(g * 100) + "%");
    }

    rows.forEach((r, i) => {
      const cy = T + i * rh + rh / 2;
      const g = el("g", { style: "cursor:pointer" }, s);
      el("rect", { x: 0, y: cy - rh / 2, width: W, height: rh, fill: "transparent" }, g);
      el("text", { x: L - 8, y: cy + 4, "text-anchor": "end", class: "lab" }, g, r.scene);
      el("line", {
        x1: x(r.zsr), x2: x(r.lsr), y1: cy, y2: cy,
        stroke: r.d >= 0 ? "var(--good)" : "var(--bad)", "stroke-width": 2.5,
      }, g);
      el("circle", { cx: x(r.zsr), cy, r: 4, fill: "var(--zs)" }, g);
      el("circle", { cx: x(r.lsr), cy, r: 4.5, fill: "var(--lm)" }, g);
      el("text", {
        x: W - R + 6, y: cy + 4,
        style: `fill:${r.d >= 0 ? "var(--good)" : "var(--bad)"}`,
      }, g, (r.d >= 0 ? "+" : "") + Math.round(r.d * 100));
      if (onSelect) g.addEventListener("click", () => onSelect(r.scene));
    });
  }

  /**
   * Horizontal bar chart (e.g., 15-method Localization Benchmark).
   */
  function horizontalBars(container, rows) {
    container.innerHTML = "";
    const rh = 24, T = 24, B = 10, L = 134, R = 60, W = 640, H = T + rows.length * rh + B;
    const s = el("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%", style: "min-width:480px", role: "img" }, container);
    const x = v => L + (W - L - R) * v;

    for (const g of [0, 0.25, 0.5, 0.75, 1]) {
      el("line", { x1: x(g), x2: x(g), y1: T - 6, y2: H - B, stroke: "var(--rule)" }, s);
      el("text", { x: x(g), y: T - 10, "text-anchor": "middle" }, s, Math.round(g * 100) + "%");
    }

    rows.forEach((r, i) => {
      const y0 = T + i * rh + 4;
      const fill = r.look_around ? (r.family === "VLM" ? "var(--lvlm)" : "var(--lm)") : "var(--zs)";
      el("text", { x: L - 8, y: y0 + 12, "text-anchor": "end", class: "lab" }, s, r.method);
      el("rect", { x: L, y: y0, width: Math.max(2, x(r.room_acc) - L), height: 15, fill, rx: 3 }, s);
      el("text", { x: x(r.room_acc) + 6, y: y0 + 12, class: r.look_around ? "val-lab" : "" }, s, (r.room_acc * 100).toFixed(0) + "%");
    });
  }

  /**
   * Interactive 61 m Real-Robot Route Schematic (O1 / I1 across 8 zones).
   */
  function realRouteSchematic(container, marks, episodes, activeEp, onSelect) {
    container.innerHTML = "";
    const W = 840, H = 195, L = 34, R = 34;
    const minX = -6, maxX = 58;
    const sx = x => L + ((x - minX) / (maxX - minX)) * (W - L - R);
    const s = el("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%", style: "min-width:640px", role: "img" }, container);

    // Zone bands
    const zones = [
      { label: "Robotics Lab", lo: -5.5, hi: 0.5, c: "var(--lm-soft)" },
      { label: "Corridor", lo: 0.5, hi: 22.5, c: "var(--zs-soft)" },
      { label: "Lobby / MK", lo: 22.5, hi: 31.2, c: "var(--vlm-soft)" },
      { label: "Kitchen", lo: 31.2, hi: 40.5, c: "var(--photo-soft)" },
      { label: "Lounge", lo: 40.5, hi: 52.6, c: "var(--lvlm-soft)" },
      { label: "Game Rm", lo: 52.6, hi: 57.5, c: "var(--good-soft)" },
    ];
    zones.forEach(z => {
      el("rect", {
        x: sx(z.lo), y: 20, width: sx(z.hi) - sx(z.lo), height: 132,
        fill: z.c, opacity: 0.55, rx: 4,
      }, s);
      el("text", {
        x: (sx(z.lo) + sx(z.hi)) / 2, y: 14, "text-anchor": "middle", class: "lab",
      }, s, z.label);
    });

    // Main corridor spine
    const yAxis = 100;
    el("line", { x1: sx(-4.6), x2: sx(56.5), y1: yAxis, y2: yAxis, stroke: "var(--rule-strong)", "stroke-width": 3, "stroke-linecap": "round" }, s);

    // Distance ticks
    for (const m of [0, 10, 20, 30, 40, 50]) {
      el("line", { x1: sx(m), x2: sx(m), y1: yAxis + 32, y2: yAxis + 37, stroke: "var(--muted)" }, s);
      el("text", { x: sx(m), y: yAxis + 48, "text-anchor": "middle" }, s, m + " m");
    }

    // Arcs for each episode in current chain
    const epObj = episodes.find(e => e.episode === activeEp) || episodes[0];
    const chainEps = episodes.filter(e => e.chain === epObj.chain);
    const isOutbound = epObj.chain.startsWith("O");
    chainEps.forEach((ep, idx) => {
      const x1 = sx(ep.start_x), x2 = sx(ep.goal_x);
      const isAct = ep.episode === activeEp;
      const vmOk = ep.runs.vlm_map && ep.runs.vlm_map.sr_1_5;
      const arcH = 26 + (idx % 3) * 12;
      const midX = (x1 + x2) / 2;
      const dir = isOutbound ? -1 : 1;
      const yCtrl = yAxis + dir * (isAct ? 56 : arcH);
      const pathD = `M ${x1} ${yAxis} Q ${midX} ${yCtrl} ${x2} ${yAxis}`;
      const g = el("g", { style: "cursor:pointer" }, s);
      el("path", {
        d: pathD, fill: "none",
        stroke: isAct ? "var(--lm)" : (vmOk ? "var(--good)" : "var(--muted)"),
        "stroke-width": isAct ? 3.2 : 1.6,
        opacity: isAct ? 1 : 0.42,
        "stroke-dasharray": isAct ? "none" : "4 3",
      }, g);
      if (isAct) {
        const clampedX = Math.max(L + 70, Math.min(W - R - 70, midX));
        const yLab = dir < 0 ? 37 : 178;
        el("rect", { x: clampedX - 66, y: yLab - 12, width: 132, height: 18, rx: 5, fill: "var(--lm)" }, g);
        el("text", { x: clampedX, y: yLab + 0.5, "text-anchor": "middle", style: "fill:#fff;font-weight:600;font-size:10px" }, g,
          `Ep ${ep.episode}: ${ep.start_mark}→${ep.goal_mark} (${ep.route_m.toFixed(1)}m)`);
      }
      g.addEventListener("click", () => onSelect(ep.episode));
    });

    // Marks (nodes on spine) — stagger nearby labels vertically to prevent overlap
    const usedMarks = new Set();
    chainEps.forEach(ep => { usedMarks.add(ep.start_mark); usedMarks.add(ep.goal_mark); });
    const visibleMarks = marks.filter(m => usedMarks.has(m.id));
    let prevX = -999, altFlip = false;
    visibleMarks.forEach(m => {
      const mx = sx(m.x);
      const isStart = m.id === epObj.start_mark;
      const isGoal = m.id === epObj.goal_mark;
      const tooClose = (mx - prevX) < 30;
      if (tooClose) altFlip = !altFlip;
      else altFlip = false;
      prevX = mx;

      el("circle", {
        cx: mx, cy: yAxis,
        r: (isStart || isGoal) ? 6.5 : 4,
        fill: isGoal ? "var(--good)" : (isStart ? "var(--lm)" : "var(--surface)"),
        stroke: isGoal ? "var(--good)" : "var(--lm)",
        "stroke-width": 2,
      }, s);
      const labelY = altFlip ? yAxis + 21 : (isStart || isGoal ? yAxis - 12 : yAxis - 10);
      el("text", {
        x: mx, y: labelY,
        "text-anchor": "middle",
        class: (isStart || isGoal) ? "val-lab" : "",
      }, s, m.id);
    });
  }

  /**
   * Interactive Topological Landmark Map Graph (nodes + directed text routes).
   */
  function landmarkGraph(container, mapData, selectedIdx, onSelectNode) {
    container.innerHTML = "";
    const W = 620, H = 440, cx = W / 2, cy = H / 2;
    const nodes = mapData.nodes;
    const n = nodes.length;
    const nameToIdx = new Map();
    nodes.forEach((nd, i) => nameToIdx.set(nd.name.toLowerCase(), i));

    // Arrange nodes cleanly along a smooth spiral / multi-ring layout reflecting walkthrough order
    const coords = nodes.map((nd, i) => {
      const ring = n > 28 ? (i % 2 === 0 ? 1 : 0.64) : 0.85;
      const angle = (2 * Math.PI * i) / n - Math.PI / 2;
      const rx = 225 * ring;
      const ry = 172 * ring;
      return { x: cx + rx * Math.cos(angle), y: cy + ry * Math.sin(angle) };
    });

    // Build edge pairs matching node names (exact or substring fallback)
    const resolve = name => {
      const key = name.toLowerCase();
      if (nameToIdx.has(key)) return nameToIdx.get(key);
      for (const [k, idx] of nameToIdx.entries()) {
        if (k.includes(key) || key.includes(k)) return idx;
      }
      return -1;
    };
    const resolvedEdges = mapData.edges.map((e, idx) => ({
      ...e,
      idx,
      u: resolve(e.from),
      v: resolve(e.to),
    })).filter(e => e.u >= 0 && e.v >= 0 && e.u !== e.v);

    const deg = new Array(n).fill(0);
    resolvedEdges.forEach(e => { deg[e.u]++; deg[e.v]++; });

    const s = el("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%", role: "img" }, container);

    // Subtle walkthrough backbone connecting consecutive landmarks
    for (let i = 0; i < n - 1; i++) {
      el("line", {
        x1: coords[i].x, y1: coords[i].y, x2: coords[i + 1].x, y2: coords[i + 1].y,
        stroke: "var(--rule)", "stroke-width": 1, "stroke-dasharray": "2 3",
      }, s);
    }

    // Directed navigation edges
    resolvedEdges.forEach(e => {
      const incident = selectedIdx != null && (e.u === selectedIdx || e.v === selectedIdx);
      const p1 = coords[e.u], p2 = coords[e.v];
      const mx = (p1.x + p2.x) / 2 + (cy - (p1.y + p2.y) / 2) * 0.12;
      const my = (p1.y + p2.y) / 2 + ((p1.x + p2.x) / 2 - cx) * 0.12;
      el("path", {
        d: `M ${p1.x} ${p1.y} Q ${mx} ${my} ${p2.x} ${p2.y}`,
        fill: "none",
        stroke: incident ? "var(--lm)" : "var(--rule-strong)",
        "stroke-width": incident ? 2.4 : 1.15,
        opacity: selectedIdx == null ? 0.65 : (incident ? 0.95 : 0.18),
      }, s);
    });

    // Nodes
    nodes.forEach((nd, i) => {
      const c = coords[i];
      const isSel = i === selectedIdx;
      const isNbr = selectedIdx != null && resolvedEdges.some(e =>
        (e.u === selectedIdx && e.v === i) || (e.v === selectedIdx && e.u === i)
      );
      const r = isSel ? 9 : Math.min(7, 4.2 + deg[i] * 0.65);
      const g = el("g", { class: "graph-node" }, s);
      el("circle", {
        cx: c.x, cy: c.y, r,
        fill: isSel ? "var(--lm)" : (isNbr ? "var(--vlm)" : (deg[i] > 0 ? "var(--surface)" : "var(--zs-soft)")),
        stroke: isSel ? "var(--lm)" : (isNbr ? "var(--vlm)" : (deg[i] > 0 ? "var(--lm)" : "var(--zs)")),
        "stroke-width": isSel ? 2.5 : 1.6,
        opacity: selectedIdx == null || isSel || isNbr ? 1 : 0.45,
      }, g);

      // Show short label for selected, neighbors, or hub nodes
      if (isSel || isNbr || (selectedIdx == null && (deg[i] >= 2 || i % Math.max(2, Math.floor(n / 10)) === 0))) {
        const shortName = nd.name.length > 22 ? nd.name.slice(0, 21) + "…" : nd.name;
        const dx = c.x >= cx ? 10 : -10;
        const anchor = c.x >= cx ? "start" : "end";
        el("text", {
          x: c.x + dx, y: c.y + 3.5, "text-anchor": anchor,
          class: isSel ? "val-lab" : "lab",
          style: isSel ? "font-size:11px;fill:var(--lm)" : "font-size:9.5px",
        }, g, shortName);
      }
      el("title", {}, g, `${nd.name}: ${nd.desc}`);
      g.addEventListener("click", () => onSelectNode(i));
    });

    return resolvedEdges;
  }

  window.ROBONAV_CHARTS = {
    groupedBars,
    sceneDumbbell,
    horizontalBars,
    realRouteSchematic,
    landmarkGraph,
  };
})();
