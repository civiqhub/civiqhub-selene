// Copyright 2026 CiviqHub SAS
// SPDX-License-Identifier: Apache-2.0
//
// The live view of the bench. The DOM is built with textContent only: no snapshot value is
// ever parsed as HTML. The snapshot comes from the server-sent event stream; when the stream
// drops, the browser reconnects by itself and the last snapshot stays on screen, marked stale.
//
// One environment is shown at a time: the switcher changes the whole page. The choice and
// the view live in the address (#env=...&view=...), so that a link opens the same page.
"use strict";

(function () {
  const $ = (id) => document.getElementById(id);
  const SVG = "http://www.w3.org/2000/svg";
  const STATUS = ["fail", "warn", "unknown", "pass", "info"];
  const VIEWS = ["overview", "flow", "anatomy", "configurations"];
  const STAGES = [
    ["initialization", "Initialization"],
    ["spectral_embedding", "Spectral embedding"],
    ["spectral_clustering", "Spectral k-means"],
    ["iteration", "EM iterations"],
    ["finish", "Finish"],
  ];
  const STAGE_NAMES = {
    run: "Whole run",
    start: "One start",
    initialization: "Initialization",
    spectral_embedding: "Spectral embedding (SVD)",
    spectral_embedding_cached: "Spectral embedding (cache)",
    spectral_clustering: "Spectral k-means",
    iteration: "One EM iteration (_step)",
    finish: "Finish",
  };
  const SYMBOLS = [
    ["M", "voters"], ["P", "items"], ["S", "states of a cell (levels + no vote)"],
    ["Q", "groups"], ["L", "blocks"], ["C", "profiles of the mixed model, Q^L"],
    ["G", "scales"], ["K", "levels of a scale"], ["T", "iterations of an inner loop"],
    ["d", "singular vectors kept"], ["n, k", "rows and clusters of k-means"],
  ];
  let last = null;
  const state = { env: null, view: "overview", flowWindow: "1h", window: "1h" };

  // Building blocks ---------------------------------------------------------------------

  function el(tag, attrs, children) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(attrs || {})) {
      if (value == null) continue;
      if (key === "text") node.textContent = value;
      else node.setAttribute(key, value);
    }
    for (const child of children || []) if (child) node.appendChild(child);
    return node;
  }

  function svg(tag, attrs, children) {
    const node = document.createElementNS(SVG, tag);
    for (const [key, value] of Object.entries(attrs || {})) {
      if (key === "text") node.textContent = value;
      else node.setAttribute(key, String(value));
    }
    for (const child of children || []) if (child) node.appendChild(child);
    return node;
  }

  function pill(status, label) {
    const safe = STATUS.includes(status) ? status : "unknown";
    return el("span", { class: "pill " + safe, text: label || safe });
  }

  function ago(seconds) {
    if (seconds == null) return "never";
    const age = Math.max(0, Date.now() / 1000 - seconds);
    if (age < 90) return Math.round(age) + " s ago";
    if (age < 5400) return Math.round(age / 60) + " min ago";
    return Math.round(age / 3600) + " h ago";
  }

  function num(value, digits) {
    if (value == null || Number.isNaN(value)) return "n/a";
    return Number(value).toLocaleString("en-US", {
      maximumFractionDigits: digits == null ? 0 : digits,
      minimumFractionDigits: 0,
    });
  }

  function seconds(value) {
    if (value == null || Number.isNaN(value)) return "n/a";
    if (value === 0) return "0 s";
    if (value < 0.001) return num(value * 1e6, 0) + " µs";
    if (value < 1) return num(value * 1000, value < 0.01 ? 2 : 1) + " ms";
    if (value < 120) return num(value, 2) + " s";
    return num(value / 60, 1) + " min";
  }

  function bytes(value) {
    if (value == null) return "n/a";
    const mib = value / 1048576;
    return mib >= 1024 ? num(mib / 1024, 2) + " GiB" : num(mib, 0) + " MiB";
  }

  function counts(map) {
    const entries = Object.entries(map || {}).filter(([, v]) => v >= 0.5);
    if (!entries.length) return "none";
    return entries.sort().map(([k, v]) => k + " " + num(v)).join(", ");
  }

  function kv(pairs) {
    const dl = el("dl", { class: "kv" });
    for (const [key, value] of pairs) {
      dl.appendChild(el("dt", { text: key }));
      dl.appendChild(typeof value === "string" ? el("dd", { text: value }) : el("dd", {}, [value]));
    }
    return dl;
  }

  function table(headers, rows, numeric) {
    const head = el("tr", {}, headers.map((h, i) => el("th", { text: h, class: numeric && numeric[i] ? "num" : null, scope: "col" })));
    const body = el("tbody", {}, rows.map((row) =>
      el("tr", {}, row.map((cell, i) => {
        const td = el("td", { class: numeric && numeric[i] ? "num" : null });
        if (cell instanceof Node) td.appendChild(cell); else td.textContent = cell == null ? "n/a" : String(cell);
        return td;
      }))
    ));
    return el("div", { class: "scroll" }, [el("table", {}, [el("thead", {}, [head]), body])]);
  }

  function card(title, children, extra) {
    return el("section", { class: "card" + (extra ? " " + extra : "") }, [title ? el("h2", { text: title }) : null, ...children]);
  }

  function tile(label, value, hint) {
    return el("div", { class: "tile" }, [
      el("div", { class: "tile-label", text: label }),
      el("div", { class: "tile-value", text: value }),
      hint ? el("div", { class: "tile-hint", text: hint }) : null,
    ]);
  }

  function toggle(options, current, onChange, label) {
    return el("div", { class: "toggle", role: "group", "aria-label": label },
      options.map((option) => {
        const button = el("button", { type: "button", text: option, "aria-pressed": option === current ? "true" : "false" });
        button.addEventListener("click", () => onChange(option));
        return button;
      })
    );
  }

  function code(text) {
    return text ? el("code", { text: text }) : el("span", { class: "muted", text: "not reported yet" });
  }

  // Charts: inline SVG built with createElementNS, no style attribute (CSP) -----------------

  function chart(title, series, options) {
    const opts = options || {};
    const width = 640, height = 180, left = 52, right = 8, top = 8, bottom = 22;
    const box = el("figure", { class: "chart" });
    box.appendChild(el("figcaption", { text: title }));
    const all = series.flatMap((s) => s.points);
    if (!all.length) {
      box.appendChild(el("div", { class: "empty", text: opts.empty || "No data in the last 6 hours." }));
      return box;
    }
    const t0 = Math.min(...all.map((p) => p[0])), t1 = Math.max(...all.map((p) => p[0]));
    const vmax = Math.max(opts.min || 0, ...all.map((p) => p[1])) || 1;
    const x = (t) => left + ((t - t0) / Math.max(1, t1 - t0)) * (width - left - right);
    const y = (v) => top + (1 - v / vmax) * (height - top - bottom);
    const format = opts.format || ((v) => num(v, 2));
    const plot = svg("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": title, class: "plot" });
    for (const fraction of [0, 0.5, 1]) {
      const v = vmax * fraction;
      plot.appendChild(svg("line", { x1: left, x2: width - right, y1: y(v), y2: y(v), class: "grid" }));
      plot.appendChild(svg("text", { x: left - 6, y: y(v) + 4, class: "axis", "text-anchor": "end", text: format(v) }));
    }
    for (const [t, anchor] of [[t0, "start"], [t1, "end"]]) {
      const label = new Date(t * 1000).toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" });
      plot.appendChild(svg("text", { x: x(t), y: height - 6, class: "axis", "text-anchor": anchor, text: label }));
    }
    series.forEach((s, index) => {
      if (!s.points.length) return;
      const d = s.points.map((p, i) => (i ? "L" : "M") + x(p[0]).toFixed(1) + " " + y(p[1]).toFixed(1)).join(" ");
      plot.appendChild(svg("path", { d: d, class: "line s" + (index % 6) }, [svg("title", { text: s.name })]));
    });
    box.appendChild(plot);
    const legend = el("div", { class: "legend" });
    series.forEach((s, index) => {
      const latest = s.points.length ? s.points[s.points.length - 1][1] : null;
      legend.appendChild(el("span", { class: "key" }, [
        el("span", { class: "swatch s" + (index % 6) }),
        el("span", { text: s.name + " · now " + (latest == null ? "n/a" : format(latest)) }),
      ]));
    });
    box.appendChild(legend);
    return box;
  }

  // Views -----------------------------------------------------------------------------------

  function checks(list) {
    return table(["Check", "Status", "What it says"], list.map((check) => [
      el("span", { class: "mono", text: check.id }),
      pill(check.status),
      el("div", {}, [el("div", { text: check.title }), el("div", { class: "detail", text: check.detail })]),
    ]));
  }

  function overview(env, snapshot) {
    const p = env.pipeline || {};
    const images = Object.entries(env.digests || {}).sort().map(([c, d]) => el("div", {}, [el("span", { class: "muted", text: c + " " }), el("code", { text: d })]));
    return [
      el("div", { class: "cols" }, [
        card("Checks", [checks(env.checks || [])]),
        el("div", { class: "stack" }, [
          card("Pipeline", [kv([
            ["Computing now", p.busy == null ? "n/a" : p.busy >= 1 ? "yes" : "no"],
            ["Submissions (24 h)", counts(p.submissions_24h)],
            ["Computations (24 h)", counts(p.jobs_24h)],
            ["p95 duration (24 h)", p.duration_p95_24h == null ? "n/a" : seconds(p.duration_p95_24h)],
            ["Probe runs (24 h)", counts(p.probe_runs_24h)],
            ["Last probe success", p.probe_last_success ? ago(p.probe_last_success) : "never"],
          ])]),
          card("Running images", images.length ? images : [el("div", { class: "muted", text: "none seen" })]),
          card("Across environments", [checks(snapshot.cross || [])]),
        ]),
      ]),
    ];
  }

  function notInstrumented(a) {
    if (a && a.instrumented) return null;
    return el("p", { class: "note", text: "This environment does not report the progress of its computations yet: its image predates the progress pipe of the worker. Flow counts still show; the anatomy fills once the new image runs." });
  }

  function flow(env, snapshot) {
    const a = env.anatomy || {};
    const f = a.flow || {};
    const w = (f.windows || {})[state.flowWindow] || {};
    const g = env.graphs || {};
    const graphs = snapshot.graphs || {};
    const empty = graphs.available === false ? "Graphs unavailable: the range queries of Prometheus are not served (route query_range)." : null;
    const jobTimes = (f.job_seconds || {})[state.window] || {};
    return [
      notInstrumented(a),
      card("Load and flow", [
        el("div", { class: "row" }, [toggle(["5m", "1h", "24h"], state.flowWindow, (v) => { state.flowWindow = v; draw(); }, "Window of the counts")]),
        el("div", { class: "tiles" }, [
          tile("Running now", f.running == null ? "n/a" : num(f.running) + " / " + num(f.slots) + " slot", "one computation at a time"),
          tile("Accepted", num((w.submissions || {}).accepted), "submissions, last " + state.flowWindow),
          tile("Waiting (refused busy)", num(w.waiting), "no queue: the caller retries after Retry-After"),
          tile("Delivered", num(w.succeeded), "computations succeeded"),
          tile("Failed", num(w.failed), counts(w.failed_by_reason)),
          tile("Typical duration", seconds(jobTimes.p50), "p95 " + seconds(jobTimes.p95) + " (" + state.window + ")"),
        ]),
        kv([["Submissions by outcome", counts(w.submissions)], ["Queue", f.queue || "n/a"]]),
      ]),
      el("div", { class: "charts" }, [
        chart("Computing (0 idle, 1 busy)", g.busy || [], { empty: empty, min: 1, format: (v) => num(v, 1) }),
        chart("Submissions per minute, by outcome", g.submissions || [], { empty: empty }),
        chart("Computations finished per minute, by state", g.jobs || [], { empty: empty }),
        chart("Duration of a computation, p95", g.job_p95 || [], { empty: empty, format: seconds }),
      ]),
    ];
  }

  function live(a) {
    const l = a.live || {};
    const q = l.quantities || {};
    const strip = el("ol", { class: "stages", "aria-label": "Stages of a run" }, STAGES.map(([key, name]) => {
      const current = l.running && l.stage === key;
      return el("li", { class: current ? "current" : null, "aria-current": current ? "step" : null, text: name });
    }));
    if (!l.running) {
      return card("Now", [strip, el("p", { class: "muted", text: "Idle: no computation is running." })]);
    }
    const elapsed = q.started_at_seconds ? Math.max(0, Date.now() / 1000 - q.started_at_seconds) : null;
    return card("Now", [
      strip,
      el("div", { class: "tiles" }, [
        tile("Stage", STAGE_NAMES[l.stage] || l.stage || "n/a"),
        tile("Shape", "Q " + num(q.n_groups) + " × L " + num(q.n_blocks)),
        tile("Matrix", num(q.n_voters) + " × " + num(q.n_items), num(q.n_cells) + " cells, " + num(q.n_votes) + " votes"),
        tile("Start", num((q.start || 0) + 1) + " / " + num(q.n_starts)),
        tile("Iteration", num(q.iteration) + " / " + num(q.max_iterations), num(q.iterations_done) + " done in this run"),
        tile("Elapsed", elapsed == null ? "n/a" : seconds(elapsed)),
      ]),
    ], "live");
  }

  function anatomyView(env, snapshot) {
    const a = env.anatomy || {};
    const g = env.graphs || {};
    const graphs = snapshot.graphs || {};
    const empty = graphs.available === false ? "Graphs unavailable: the range queries of Prometheus are not served (route query_range)." : null;
    const win = state.window;
    const rows = (a.stages || []).map((r) => [
      el("div", {}, [el("div", { text: STAGE_NAMES[r.stage] || r.stage }), el("div", { class: "detail", text: r.model })]),
      code(r.function),
      el("span", { class: "mono", text: r.complexity || "n/a" }),
      seconds(r["p50_" + win]),
      seconds(r["p95_" + win]),
      num(r["count_" + win]),
    ]);
    const perSecond = Object.entries((a.iterations || {}).per_second_5m || {}).map(([m, v]) => m + " " + num(v, 1) + "/s").join(", ") || "none";
    return [
      notInstrumented(a),
      live(a),
      card("Anatomy of a computation", [
        el("div", { class: "row" }, [
          toggle(["1h", "24h"], win, (v) => { state.window = v; draw(); }, "Window of the typical durations"),
          el("span", { class: "muted", text: "Iterations per second now: " + perSecond }),
        ]),
        rows.length
          ? table(["Stage", "Python function", "Expected cost", "Median", "p95", "Count"], rows, [false, false, false, true, true, true])
          : el("p", { class: "muted", text: "No stage measured in this window." }),
        el("p", { class: "detail", text: "A run is n_starts starts; each start is an initialization, then EM iterations until the gain of objective goes under the tolerance or max_iterations is reached; the best start goes to the finish. The cache row is the SVD read again for a later start." }),
      ]),
      el("div", { class: "charts" }, [
        chart("EM iterations per second", g.iterations || [], { empty: empty, format: (v) => num(v, 1) }),
        chart("Duration of one EM iteration, p95", g.iteration_p95 || [], { empty: empty, format: seconds }),
      ]),
    ];
  }

  function configurations(env) {
    const a = env.anatomy || {};
    const it = a.iterations || {};
    const c = a.configuration || {};
    const win = state.window;
    const byConfig = (it.by_configuration || []).map((r) => [r.model, r.shape, r.size, num(r["runs_" + win]), num(r["count_" + win]), seconds(r["p50_" + win]), seconds(r["p95_" + win])]);
    const perStart = Object.entries(it.per_start || {}).map(([model, windows]) => {
      const r = windows[win] || {};
      return [model, num(r.starts), r.converged_share == null ? "n/a" : num(r.converged_share * 100, 1) + " %", num(r.iterations_p50, 1), num(r.iterations_p95, 1)];
    });
    const loops = Object.entries((it.inner_loops || {})[win] || {}).map(([loop, r]) => [loop, seconds(r.seconds_p50), num(r.iterations_p95, 1)]);
    const pod = c.pod || {};
    return [
      notInstrumented(a),
      card("Typical times by configuration", [
        el("div", { class: "row" }, [toggle(["1h", "24h"], win, (v) => { state.window = v; draw(); }, "Window")]),
        byConfig.length
          ? table(["Model", "Shape Q×L", "Size (cells)", "Runs", "Iterations", "Iteration median", "Iteration p95"], byConfig, [false, false, false, true, true, true, true])
          : el("p", { class: "muted", text: "No iteration measured in this window." }),
      ]),
      el("div", { class: "cols" }, [
        card("Starts and convergence", [
          perStart.length ? table(["Model", "Starts", "Converged", "Iterations median", "Iterations p95"], perStart, [false, true, true, true, true]) : el("p", { class: "muted", text: "No start measured in this window." }),
          el("h3", { text: "Inner loops" }),
          loops.length ? table(["Loop", "Duration median", "Iterations p95"], loops, [false, true, true]) : el("p", { class: "muted", text: "No inner loop measured in this window." }),
        ]),
        card("Worker", [kv([
          ["Slots", num(c.slots)],
          ["Time limit", c.timeout_seconds == null ? "n/a" : seconds(c.timeout_seconds)],
          ["CPU-time limit", c.cpu_limit_seconds == null ? "n/a" : seconds(c.cpu_limit_seconds)],
          ["Numerical threads", num(c.threads)],
          ["Memory limit of a computation", bytes(c.memory_limit_bytes)],
          ["Peak memory, last computation", bytes(c.last_peak_rss_bytes)],
          ["Pod CPU request / limit", num(pod["cpu/request"], 2) + " / " + (pod["cpu/limit"] == null ? "none" : num(pod["cpu/limit"], 2))],
          ["Pod memory request / limit", bytes(pod["memory/request"]) + " / " + bytes(pod["memory/limit"])],
        ])]),
      ]),
      card("Letters of the costs", [kv(SYMBOLS.map(([k, v]) => [k, v]))]),
    ];
  }

  // Page --------------------------------------------------------------------------------------

  function readAddress() {
    const params = new URLSearchParams(location.hash.slice(1));
    if (params.get("env")) state.env = params.get("env");
    if (VIEWS.includes(params.get("view"))) state.view = params.get("view");
    if (!state.env) { try { state.env = localStorage.getItem("selene-bench-env"); } catch (e) { /* storage off */ } }
  }

  function writeAddress() {
    const params = new URLSearchParams({ env: state.env || "", view: state.view });
    history.replaceState(null, "", "#" + params.toString());
    try { localStorage.setItem("selene-bench-env", state.env || ""); } catch (e) { /* storage off */ }
  }

  function switcher(envs) {
    const buttons = envs.map((env) => {
      const selected = env.key === state.env;
      const button = el("button", { type: "button", role: "tab", "aria-selected": selected ? "true" : "false", class: "env " + (STATUS.includes(env.status) ? env.status : "unknown") }, [
        el("span", { class: "dot", "aria-hidden": "true" }),
        el("span", { text: env.name }),
        el("span", { class: "visually-hidden", text: " (" + env.status + ")" }),
      ]);
      button.addEventListener("click", () => { state.env = env.key; writeAddress(); draw(); });
      return button;
    });
    if (!envs.some((env) => env.name === "prod")) {
      buttons.push(el("button", { type: "button", role: "tab", disabled: "disabled", class: "env", title: "No production instance yet (prod-par-1)" }, [el("span", { text: "prod" }), el("span", { class: "muted", text: " · not deployed" })]));
    }
    $("environments").replaceChildren(...buttons);
  }

  function draw() {
    if (!last) return;
    const envs = last.environments || [];
    if (!envs.some((env) => env.key === state.env)) state.env = envs.length ? envs[0].key : null;
    switcher(envs);
    for (const button of document.querySelectorAll("#tabs button")) {
      button.setAttribute("aria-selected", button.dataset.tab === state.view ? "true" : "false");
    }
    const env = envs.find((e) => e.key === state.env);
    if (!env) { $("view").replaceChildren(el("p", { class: "muted", text: "No environment configured." })); return; }
    $("overall").replaceWith(Object.assign(pill(env.status, env.name + ": " + env.status), { id: "overall" }));
    const head = el("div", { class: "envhead" }, [el("h2", { text: env.name }), el("span", { class: "muted", text: env.cluster + " / " + env.namespace })]);
    const views = { overview: overview, flow: flow, anatomy: anatomyView, configurations: configurations };
    $("view").replaceChildren(head, ...views[state.view](env, last).filter(Boolean));
  }

  function render(snapshot) {
    last = snapshot;
    $("updated").textContent = "updated " + ago(snapshot.generated_at);
    const warning = $("warning");
    const failed = snapshot.failed_queries || [];
    if (snapshot.prometheus !== "up") {
      warning.textContent = "The central Prometheus cannot be read: the figures below are unknown.";
      warning.hidden = false;
    } else if (failed.length) {
      warning.textContent = failed.length + " query(ies) failed: " + failed.join(", ");
      warning.hidden = false;
    } else {
      warning.hidden = true;
    }
    draw();
  }

  function connect() {
    const source = new EventSource("/api/stream");
    source.addEventListener("open", () => { $("link").textContent = "stream: live"; });
    source.addEventListener("error", () => { $("link").textContent = "stream: reconnecting (data may be stale)"; });
    source.addEventListener("snapshot", (event) => {
      try { render(JSON.parse(event.data)); } catch (error) { $("link").textContent = "stream: unreadable snapshot"; }
    });
  }

  for (const button of document.querySelectorAll("#tabs button")) {
    button.addEventListener("click", () => { state.view = button.dataset.tab; writeAddress(); draw(); });
  }
  window.addEventListener("hashchange", () => { readAddress(); draw(); });
  readAddress();
  setInterval(() => { if (last) $("updated").textContent = "updated " + ago(last.generated_at); }, 5000);
  connect();
})();
