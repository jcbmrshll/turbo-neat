// The run's metrics as charts: "a/b" metrics chart together under "a", max_, mean_
// and min_ variants of one quantity under its name, and a condensed quantity (e.g.
// mean_condensed_connections, only what's on a path from the inputs to the outputs)
// with the whole of it (mean_connections). Species' series are named and coloured
// after their species, and the species map (species-map.js) of the epoch shown ends
// the grid. Each chart has a crosshair over its series; a click picks the epoch the
// page shows, which every chart marks.
//
// A view (SPEC.md §7): it reads the metrics through host as the run logs them, and
// keeps the window of epochs shown and whether a quantity's max and min show beside
// its mean as preferences.

import { h } from "./dom.js";
import { speciesAlias } from "./names.js";
import { speciesMapView } from "./species-map.js";
import { SERIES, fmt, fmtTick, hideTip, niceTicks, showTip, speciesColor, styles, w } from "./ui.js";

// charts that lead the grid; the rest follow in the order they were first logged
const CHART_ORDER = ["fitness", "fitness_against_baseline"];
// the windows offered, in epochs
const CHART_WINDOWS = [50, 200, 1000];

// Group metric keys into charts, [{name, series: [{name, key}]}]
export function groupMetrics(keys) {
  const groups = new Map();
  const add = (group, series, key) => {
    if (!groups.has(group)) groups.set(group, []);
    groups.get(group).push({ name: series, key });
  };
  const set = new Set(keys);
  for (const key of keys) {
    const slash = key.lastIndexOf("/");
    const stat = key.match(/^(max|mean|min)_(.+)$/);
    const whole = key.replace(/^(max|mean|min)_condensed_/, "$1_");
    if (slash > 0) {
      add(key.slice(0, slash), key.slice(slash + 1), key);
    } else if (whole !== key && set.has(whole)) {
      add(whole, "condensed", key);
    } else if (stat && set.has(`${stat[1]}_condensed_${stat[2]}`)) {
      add(key, "all", key);
    } else if (stat && ["max", "mean", "min"].filter((s) => set.has(`${s}_${stat[2]}`)).length > 1) {
      add(stat[2], stat[1], key);
    } else {
      add(key, key, key);
    }
  }
  for (const series of groups.values()) {
    const rank = { max: 0, mean: 1, min: 2 };
    series.sort((a, b) => (rank[a.name] ?? 3) - (rank[b.name] ?? 3));
  }
  const order = [...groups.keys()].sort((a, b) => {
    const ra = CHART_ORDER.indexOf(a), rb = CHART_ORDER.indexOf(b);
    return (ra < 0 ? 99 : ra) - (rb < 0 ? 99 : rb);
  });
  return order.map((name) => ({ name, series: groups.get(name) }));
}

export async function render({ el, host }) {
  await styles(el);
  const state = {
    rows: [],
    next: 0,
    // the epoch the page shows, or null for the latest
    epoch: (await host.location()).step,
    // the last this-many epochs, or all of them if null
    chartWindow: (await host.getPref("chartWindow")) || null,
    // of a quantity's max, mean and min, all three, or just the mean
    chartRange: (await host.getPref("chartRange")) ?? true,
  };
  // what each chart shows of the epoch shown (its epoch line, its values), to update
  // without redrawing the chart
  const updates = [];
  const title = h("div", { class: "stitle-row" });
  const grid = h("div", { class: "chart-grid" });
  el.replaceChildren(h("div", { class: "tab-panel" }, title, grid));

  const pickEpoch = (step) => host.navigate({ step });

  // the species maps logged, by step, and the card showing the one of the epoch shown
  // (or the last before it)
  const maps = { entries: [], next: 0, card: null, shown: null };
  const mapCard = () => {
    if (!maps.entries.length || singleSpecies()) return null;
    if (!maps.card) {
      const c = { hdr: h("div", { class: "card-hdr" }), body: h("div", { class: "media-body" }), foot: h("div") };
      c.el = h("div", { class: "card media-card" }, c.hdr, c.body, c.foot);
      maps.card = c;
    }
    return maps.card.el;
  };
  async function drawMap() {
    const c = maps.card;
    if (!c || !c.el.isConnected) return;
    let entry = maps.entries[0];
    for (const e of maps.entries) if (state.epoch == null || e.step <= state.epoch) entry = e;
    c.hdr.replaceChildren(h("span", { class: "title", text: "species map" }), h("span", { class: "spacer" }), h("span", { class: "latest", text: `${w.step} ${entry.step}` }));
    const width = c.body.clientWidth;
    if (maps.shown === entry.file && maps.width === width) return;
    maps.shown = entry.file;
    maps.width = width;
    const data = await host.json(entry.file);
    if (maps.shown !== entry.file) return;
    const pick = (id) => host.navigate({ tab: "Population", state: { species: String(id) } });
    const { svg, summary } = speciesMapView(data, width - 22, pick);
    c.body.replaceChildren(svg);
    c.foot.replaceChildren(h("div", { class: "net-foot", text: summary }));
  }

  // the latest value of a metric, as of the epoch shown
  const latest = (key) => {
    for (let i = state.rows.length - 1; i >= 0; i--) {
      if (state.epoch != null && state.rows[i].step > state.epoch) continue;
      const v = state.rows[i][key];
      if (v != null) return v;
    }
    return null;
  };
  // a metric's value in the epoch shown, or null if it wasn't logged then
  const valueAt = (key) => {
    const step = state.epoch ?? state.rows.at(-1)?.step;
    return state.rows.find((r) => r.step === step)?.[key] ?? null;
  };

  function metricKeys() {
    const keys = [];
    // "generation" is the step itself, already the x axis
    const seen = new Set(["step", "time", "generation"]);
    for (const row of state.rows) {
      for (const k of Object.keys(row)) {
        if (!seen.has(k)) {
          seen.add(k);
          keys.push(k);
        }
      }
    }
    return keys;
  }

  // whether the run has only ever had one species, which leaves the species charts
  // with nothing to compare
  function singleSpecies() {
    const ids = new Set();
    for (const k of metricKeys()) {
      const m = k.match(/^species_[^/]+\/s(\d+)$/);
      if (m) ids.add(m[1]);
    }
    return ids.size <= 1;
  }

  function renderCharts() {
    updates.length = 0;
    hideTip();
    const oneSpecies = singleSpecies();
    const groups = groupMetrics(metricKeys()).filter((g) => !(oneSpecies && g.name.startsWith("species_")));
    title.hidden = !groups.length;
    // the window ends at the newest epoch logged
    const last = state.rows.at(-1)?.step;
    const from = state.chartWindow && last != null ? last - state.chartWindow + 1 : -Infinity;
    grid.replaceChildren(...groups.map((g) => chartCard(g, from)), ...[mapCard()].filter(Boolean));
    // drawn to its card's width, once the grid is laid out
    maps.shown = null;
    requestAnimationFrame(drawMap);
  }

  function setChartRange(on) {
    state.chartRange = on;
    host.setPref("chartRange", on);
    renderTitle();
    renderCharts();
  }

  function setChartWindow(n) {
    state.chartWindow = n > 0 ? Math.floor(n) : null;
    host.setPref("chartWindow", state.chartWindow);
    renderTitle();
    renderCharts();
  }

  // the window of epochs the charts show: all, a preset shorter than the run, or any
  // N typed in; and whether to show each quantity's max and min
  function renderTitle() {
    const win = state.chartWindow;
    const total = state.rows.length;
    const presets = CHART_WINDOWS.filter((n) => n < total);
    const typed = win && !presets.includes(win);
    // not while a window's being typed in
    if (title.contains(document.activeElement)) return;
    const toggle = (n, text, tip) => h("button", { class: win === n ? "on" : null, text, title: tip, onclick: () => setChartWindow(n) });
    const custom = h("input", {
      type: "number",
      min: 1,
      max: total,
      step: 1,
      placeholder: "N",
      title: `show the last N ${w.steps}`,
      value: typed ? win : null,
      class: typed ? "on" : null,
      onchange: (e) => setChartWindow(Number(e.target.value)),
      onkeydown: (e) => e.key === "Enter" && e.target.blur(),
    });
    title.replaceChildren(
      h("div", { class: "stitle", text: "Metrics" }),
      h("span", { class: "spacer" }),
      h("span", { class: "scrub" },
        h("button", {
          class: state.chartRange ? "on" : null,
          text: "min/max",
          title: "show each quantity's max and min beside its mean, or just the mean",
          onclick: () => setChartRange(!state.chartRange),
        })),
      h("span", { class: "scrub" },
        h("span", { class: "dim", text: "last" }),
        toggle(null, "all", `every ${w.step}`),
        presets.map((n) => toggle(n, fmt(n), `the last ${n} ${w.steps}`)),
        custom,
        h("span", { class: "dim", text: w.steps })),
    );
  }

  function chartCard(group, from) {
    // a quantity's max and min, hidden: just its mean, in the colour it has beside them
    const ranged = group.series.some((s) => s.name === "mean");
    const shown = (s) => state.chartRange || !ranged || (s.name !== "max" && s.name !== "min");
    const species = group.name.startsWith("species_");
    const series = group.series.map((s, i) => [s, i]).filter(([s]) => shown(s)).map(([s, i]) => {
      // species_*/s<id> series are named and coloured after their species
      const id = species && s.name.match(/^s(\d+)$/);
      return {
        ...s,
        name: id ? speciesAlias(Number(id[1])) : s.name,
        color: id ? speciesColor(Number(id[1])) : SERIES[i % SERIES.length],
        points: state.rows.filter((r) => r[s.key] != null && r.step >= from).map((r) => [r.step, r[s.key]]),
      };
    });
    // a species' value is its value in the epoch shown, so one that died out (or
    // hasn't appeared yet) has none; any other metric's, its latest (tests log only
    // every so often)
    return seriesCard(group.name.replaceAll("_", " "), series, (key) => (species ? valueAt(key) : latest(key)));
  }

  // a card with a line chart of the series ([step, value] points) and each one's
  // value(key) as of the epoch shown: in the corner for one series, beside each name
  // in the legend for several
  function seriesCard(name, series, value) {
    const single = series.length === 1;
    const values = series.map(() => h("b"));
    const update = () => series.forEach((s, i) => (values[i].textContent = fmt(value(s.key))));
    update();
    updates.push(update);
    const card = h("div", { class: "card chart-card" },
      h("div", { class: "card-hdr" },
        h("span", { class: "title", text: name }),
        h("span", { class: "spacer" }),
        single && h("span", { class: "latest" }, values[0])),
      !single && h("div", { class: "legend" }, series.map((s, i) => h("span", { class: "key" }, h("i", { style: `background:${s.color}` }), s.name, values[i]))));
    const holder = h("div");
    card.append(holder);
    // drawn once the card is laid out, so the chart knows its width
    requestAnimationFrame(() => holder.replaceChildren(lineChart(series, holder.clientWidth)));
    return card;
  }

  function lineChart(series, width) {
    const W = Math.max(width, 200), H = 150;
    const all = series.flatMap((s) => s.points);
    const svg = h("svg", { class: "chart", viewBox: `0 0 ${W} ${H}`, width: W, height: H });
    if (!all.length) return svg;

    const xs = all.map((p) => p[0]), ys = all.map((p) => p[1]).filter(Number.isFinite);
    const x0 = Math.min(...xs), x1 = Math.max(...xs);
    const yt = niceTicks(Math.min(...ys), Math.max(...ys), 3);
    // room for the widest y label (9px mono is ~5.5px a character)
    const labelW = Math.max(...yt.map((t) => fmtTick(t).length)) * 5.5;
    const pad = { l: Math.max(28, labelW + 12), r: 10, t: 10, b: 18 };
    const y0 = yt[0], y1 = yt[yt.length - 1];
    const sx = (x) => pad.l + (x1 === x0 ? 0.5 : (x - x0) / (x1 - x0)) * (W - pad.l - pad.r);
    const sy = (y) => pad.t + (1 - (y - y0) / (y1 - y0)) * (H - pad.t - pad.b);

    for (const t of yt) {
      svg.append(
        h("line", { class: "grid", x1: pad.l, x2: W - pad.r, y1: sy(t), y2: sy(t) }),
        h("text", { class: "tick", x: pad.l - 6, y: sy(t) + 3, "text-anchor": "end", text: fmtTick(t) }),
      );
    }
    svg.append(h("line", { class: "axis", x1: pad.l, x2: W - pad.r, y1: H - pad.b, y2: H - pad.b }));
    const xt = niceTicks(x0, x1, Math.max(2, Math.floor((W - pad.l - pad.r) / 80))).filter((t) => t >= x0 && t <= x1 && Number.isInteger(t));
    for (const t of xt) svg.append(h("text", { class: "tick", x: sx(t), y: H - 5, "text-anchor": "middle", text: fmtTick(t) }));

    for (const s of series) {
      // break the line wherever a series skips a step (e.g. a species that died out)
      let d = "", prev = null;
      for (const [x, y] of s.points) {
        if (!Number.isFinite(y)) {
          prev = null;
          continue;
        }
        d += `${prev === null ? "M" : "L"}${sx(x).toFixed(1)},${sy(y).toFixed(1)}`;
        prev = x;
      }
      svg.append(h("path", { class: "line", d, stroke: s.color }));
    }

    // the epoch shown, when it isn't the latest
    const mark = h("line", { class: "epoch-mark", y1: pad.t, y2: H - pad.b });
    const placeMark = () => {
      const on = state.epoch != null && state.epoch >= x0 && state.epoch <= x1;
      mark.setAttribute("visibility", on ? "visible" : "hidden");
      if (on) {
        mark.setAttribute("x1", sx(state.epoch));
        mark.setAttribute("x2", sx(state.epoch));
      }
    };
    placeMark();
    updates.push(placeMark);
    svg.append(mark);

    // hover: a crosshair snapped to the nearest logged step, every series in one
    // tooltip; a click shows that epoch
    const steps = [...new Set(xs)].sort((a, b) => a - b);
    const lookup = series.map((s) => new Map(s.points));
    const cross = h("line", { class: "cross", y1: pad.t, y2: H - pad.b, visibility: "hidden" });
    const dots = series.map((s) => h("circle", { class: "hover-dot", r: 4, fill: s.color, visibility: "hidden" }));
    svg.append(cross, ...dots);
    const nearest = (e) => {
      const r = svg.getBoundingClientRect();
      const px = ((e.clientX - r.left) / r.width) * W;
      const target = x0 + ((px - pad.l) / (W - pad.l - pad.r)) * (x1 - x0);
      let best = steps[0];
      for (const st of steps) if (Math.abs(st - target) < Math.abs(best - target)) best = st;
      return best;
    };
    svg.addEventListener("click", (e) => pickEpoch(nearest(e)));
    svg.addEventListener("pointermove", (e) => {
      const best = nearest(e);
      cross.setAttribute("x1", sx(best));
      cross.setAttribute("x2", sx(best));
      cross.setAttribute("visibility", "visible");
      const rows = [];
      series.forEach((s, i) => {
        const v = lookup[i].get(best);
        const ok = v != null && Number.isFinite(v);
        dots[i].setAttribute("visibility", ok ? "visible" : "hidden");
        if (!ok) return;
        dots[i].setAttribute("cx", sx(best));
        dots[i].setAttribute("cy", sy(v));
        rows.push([v, s]);
      });
      rows.sort((a, b) => b[0] - a[0]);
      showTip(
        e.clientX,
        e.clientY,
        h("div", { class: "head", text: `${w.step} ${best}` }),
        ...rows.map(([v, s]) =>
          h("div", { class: "row" }, h("i", { style: `background:${s.color}` }), h("b", { text: fmt(v) }), series.length > 1 && h("span", { text: s.name })),
        ),
      );
    });
    svg.addEventListener("pointerleave", () => {
      cross.setAttribute("visibility", "hidden");
      dots.forEach((d) => d.setAttribute("visibility", "hidden"));
      hideTip();
    });
    return svg;
  }

  let reading = null;
  async function read() {
    const [{ rows, next }, entries] = await Promise.all([host.metrics({ since: state.next }), host.entries({ since: maps.next, key: "species_map" })]);
    state.next = next;
    maps.next = entries.next;
    maps.entries.push(...entries.rows);
    if (!rows.length && !entries.rows.length) return false;
    state.rows.push(...rows);
    state.rows.sort((a, b) => a.step - b.step);
    return true;
  }
  const refresh = () =>
    (reading ??= read()
      .then((came) => {
        if (came) {
          renderTitle();
          renderCharts();
        }
      })
      .finally(() => (reading = null)));

  await read();
  renderTitle();
  renderCharts();

  // drawn to the width they have, so again when it changes
  let lastWidth = el.clientWidth, timer = null;
  const resized = new ResizeObserver(() => {
    if (Math.abs(el.clientWidth - lastWidth) < 2) return;
    lastWidth = el.clientWidth;
    clearTimeout(timer);
    timer = setTimeout(renderCharts, 150);
  });
  resized.observe(el);

  return {
    update(change) {
      if (change.location && change.location.step !== state.epoch) {
        state.epoch = change.location.step;
        updates.forEach((u) => u());
        drawMap();
      }
      if (change.run) refresh();
      if (change.theme) renderCharts();
    },
    destroy() {
      resized.disconnect();
      hideTip();
    },
  };
}
