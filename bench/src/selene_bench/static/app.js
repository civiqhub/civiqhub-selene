// Copyright 2026 CiviqHub SAS
// SPDX-License-Identifier: Apache-2.0
//
// The live view of the bench. The DOM is built with textContent only: no snapshot value is
// ever parsed as HTML. The snapshot comes from the server-sent event stream; when the stream
// drops, the browser reconnects by itself and the last snapshot stays on screen, marked stale.
"use strict";

(function () {
  const $ = (id) => document.getElementById(id);
  const STATUS = ["fail", "warn", "unknown", "pass", "info"];
  let last = null;

  function el(tag, attrs, children) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(attrs || {})) {
      if (key === "text") node.textContent = value;
      else node.setAttribute(key, value);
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
    return Number(value).toFixed(digits == null ? 0 : digits);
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
      dl.appendChild(el("dd", { text: value }));
    }
    return dl;
  }

  function checks(list) {
    const body = el("tbody");
    for (const check of list) {
      body.appendChild(
        el("tr", {}, [
          el("td", { class: "id", text: check.id }),
          el("td", { class: "st" }, [pill(check.status)]),
          el("td", {}, [
            el("div", { text: check.title }),
            el("div", { class: "detail", text: check.detail }),
          ]),
        ])
      );
    }
    return el("table", {}, [body]);
  }

  function pipeline(p) {
    return kv([
      ["Computing now", p.busy == null ? "n/a" : p.busy >= 1 ? "yes" : "no"],
      ["Submissions (24 h)", counts(p.submissions_24h)],
      ["Computations (24 h)", counts(p.jobs_24h)],
      ["p95 duration (24 h)", p.duration_p95_24h == null ? "n/a" : num(p.duration_p95_24h, 1) + " s"],
      ["Probe runs (24 h)", counts(p.probe_runs_24h)],
      ["Last probe success", p.probe_last_success ? ago(p.probe_last_success) : "never"],
    ]);
  }

  function digests(map) {
    const pairs = Object.entries(map || {});
    if (!pairs.length) return null;
    const box = el("div");
    for (const [container, digest] of pairs.sort()) {
      box.appendChild(el("div", {}, [el("span", { class: "muted", text: container + " " }), el("code", { text: digest })]));
    }
    return box;
  }

  function environment(env) {
    return el("article", { class: "card" }, [
      el("div", { class: "head" }, [
        el("div", {}, [
          el("h2", { text: env.name }),
          el("div", { class: "muted", text: env.cluster + " / " + env.namespace }),
        ]),
        pill(env.status),
      ]),
      el("h3", { text: "Checks" }),
      checks(env.checks || []),
      el("h3", { text: "Pipeline" }),
      pipeline(env.pipeline || {}),
      el("h3", { text: "Running images" }),
      digests(env.digests) || el("div", { class: "muted", text: "none seen" }),
    ]);
  }

  function render(snapshot) {
    last = snapshot;
    $("overall").replaceWith(Object.assign(pill(snapshot.status, "overall: " + snapshot.status), { id: "overall" }));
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
    const cross = $("cross");
    cross.replaceChildren(el("h2", { text: "Across environments" }), checks(snapshot.cross || []));
    $("environments").replaceChildren(...(snapshot.environments || []).map(environment));
  }

  function connect() {
    const source = new EventSource("/api/stream");
    source.addEventListener("open", () => { $("link").textContent = "stream: live"; });
    source.addEventListener("error", () => { $("link").textContent = "stream: reconnecting (data may be stale)"; });
    source.addEventListener("snapshot", (event) => {
      try { render(JSON.parse(event.data)); } catch (error) { $("link").textContent = "stream: unreadable snapshot"; }
    });
  }

  setInterval(() => { if (last) $("updated").textContent = "updated " + ago(last.generated_at); }, 5000);
  connect();
})();
