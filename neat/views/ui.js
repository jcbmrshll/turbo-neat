// What the views share: number formats, the tooltip, species' colours and members'
// names, networks drawn (and lit up by what they did in an episode), who played which
// seat of a game, and the names under a race's cars. Every view is plain DOM built
// with h(), and labels that come from a run (metric names, config values) only ever
// go in as text.

import { h } from "./dom.js";
import { NdArray, traceNetwork } from "./episodes.js";
import { BLUE, ORANGE } from "./palette.js";
import { WIDE_INPUTS, inputGroups } from "./groups.js";

export const SERIES = ["--s1", "--s2", "--s3", "--s4", "--s5", "--s6"].map((v) => `var(${v})`);

// what a step of the run is called: an epoch is one iteration of the run, and a
// member is born into a generation and alive for epochs
export const w = { step: "epoch", steps: "epochs", a: "an epoch" };

// the views' styles, once per frame, and the class they're scoped to on `el`
let styled = null;
export function styles(el) {
  styled ??= new Promise((resolve) => {
    const link = h("link", { rel: "stylesheet", href: new URL("./style.css", import.meta.url).href });
    link.addEventListener("load", resolve);
    link.addEventListener("error", resolve);
    document.head.append(link);
  });
  el.classList.add("neat-dash");
  return styled;
}

// the theme's colour for a CSS variable, as "#rrggbb", or `fallback`
export function themeColor(name, fallback) {
  const value = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  if (!value) return fallback;
  const ctx = document.createElement("canvas").getContext("2d");
  ctx.fillStyle = fallback;
  ctx.fillStyle = value;
  return ctx.fillStyle.startsWith("#") ? ctx.fillStyle : fallback;
}

// ---------------------------------------------------------------- helpers

export function fmt(v) {
  if (v == null || Number.isNaN(v)) return "–";
  const a = Math.abs(v);
  if (a >= 1e4) return Intl.NumberFormat("en", { notation: "compact", maximumFractionDigits: 1 }).format(v);
  if (Number.isInteger(v)) return v.toLocaleString("en");
  if (a >= 100) return v.toFixed(1);
  if (a >= 1) return v.toFixed(2);
  if (a === 0) return "0";
  return v.toPrecision(3);
}

// axis ticks are already round numbers; just drop float noise and trailing zeros
export function fmtTick(v) {
  return Math.abs(v) >= 1e4 ? fmt(v) : String(+v.toPrecision(6));
}

// one tooltip for every dashboard on the page, in what's full screen when
// something is, or it wouldn't be seen
let tip = null;
export function showTip(x, y, ...children) {
  tip ??= h("div", { class: "neat-tip", hidden: true });
  const over = document.fullscreenElement ?? document.body;
  if (tip.parentNode !== over) over.append(tip);
  // rows left out (null or false), as h leaves them out
  tip.replaceChildren(...children.filter((c) => c != null && c !== false));
  tip.hidden = false;
  const r = tip.getBoundingClientRect();
  const left = x + 14 + r.width > innerWidth ? x - 14 - r.width : x + 14;
  const top = Math.min(innerHeight - r.height - 4, Math.max(4, y - r.height / 2));
  tip.style.left = `${left}px`;
  tip.style.top = `${top}px`;
}
export function hideTip() {
  if (tip) tip.hidden = true;
}

export function niceTicks(lo, hi, count) {
  if (lo === hi) {
    const pad = Math.abs(lo) * 0.1 || 1;
    lo -= pad;
    hi += pad;
  }
  const raw = (hi - lo) / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw);
  const start = Math.floor(lo / step) * step;
  // the last tick must reach hi, or the top of the data runs off the chart
  const ticks = [+start.toPrecision(12)];
  while (ticks[ticks.length - 1] < hi) ticks.push(+(start + ticks.length * step).toPrecision(12));
  return ticks;
}

export function speciesColor(id) {
  return SERIES[((id % SERIES.length) + SERIES.length) % SERIES.length];
}

export function swatch(species) {
  return h("i", { class: "swatch", style: `background:${speciesColor(species)}` });
}

// "sandy-trout-4", with the species part (the animal in the middle) set apart
export function nameEl(name) {
  const from = name.indexOf("-");
  const to = name.lastIndexOf("-");
  if (from === to) return h("span", { class: "gname", text: name });
  return h(
    "span",
    { class: "gname" },
    name.slice(0, from),
    h("span", { class: "sp", text: name.slice(from, to) }),
    name.slice(to),
  );
}

// both tournaments picked the same parent, so its offspring is a mutated copy of it
export function selfCross(n) {
  return n.parents[0] >= 0 && n.parents[0] === n.parents[1];
}

// ---------------------------------------------------------------- network



// each node's depth, its longest path from the inputs, with every output one past
// the deepest hidden node; and the columns (or rows) that makes
function layers(net) {
  const nodes = new Map(net.nodes.map((n) => [n.id, { ...n, depth: n.kind === "input" ? 0 : 1 }]));
  // bounded so a cycle can't hang the page
  for (let pass = 0; pass < nodes.size; pass++) {
    let changed = false;
    for (const e of net.edges) {
      const a = nodes.get(e.from), b = nodes.get(e.to);
      if (a && b && b.kind !== "input" && b.depth < a.depth + 1) {
        b.depth = a.depth + 1;
        changed = true;
      }
    }
    if (!changed) break;
  }
  const hidden = [...nodes.values()].filter((n) => n.kind === "hidden");
  const outDepth = Math.max(1, ...hidden.map((n) => n.depth + 1));
  for (const n of nodes.values()) if (n.kind === "output") n.depth = outDepth;
  const columns = [];
  for (const n of nodes.values()) (columns[n.depth] ||= []).push(n);
  return { nodes, hidden, outDepth, columns };
}

// the mean of where a node's sources sit along `axis`, to order a layer by
function sourceMean(net, nodes, n, axis, fallback) {
  const at = net.edges.filter((e) => e.to === n.id).map((e) => nodes.get(e.from)?.[axis]).filter((v) => v != null);
  return at.length ? at.reduce((a, b) => a + b, 0) / at.length : fallback;
}

// Inputs in a column on the left, outputs on the right, hidden nodes between by
// depth; each input's and output's label (and value, when lit up) beside it.
// Sets each node's x, y; returns the size and the labels to draw.
function layoutAcross(net, width, withValues) {
  const { nodes, hidden, outDepth, columns } = layers(net);
  const inputs = columns[0] || [];
  const outputs = columns[outDepth] || [];
  const ROW = 20;
  const rows = Math.max(...columns.map((c) => (c ? c.length : 0)), 3);
  // deep, narrow networks still get room to fan out
  const H = Math.max(rows * ROW + 16, 240);
  // room for a value (" -0.42") after each label, when there are values
  const valueChars = withValues ? 6 : 0;
  const labelW = (list) => (Math.max(0, ...list.map((n) => (n.label || "").length)) + valueChars) * 6.2 + 12;
  const padL = Math.min(160 + valueChars * 6.2, labelW(inputs));
  const padR = Math.min(160 + valueChars * 6.2, labelW(outputs));
  const W = Math.max(width, padL + padR + 120);
  const colX = (d) => padL + (d / outDepth) * (W - padL - padR);
  // order each column by where its inputs sit, so edges cross less
  columns.forEach((col, d) => {
    if (!col) return;
    if (d > 0 && d < outDepth) {
      for (const n of col) n.order = sourceMean(net, nodes, n, "y", H / 2);
      col.sort((a, b) => a.order - b.order);
    } else {
      col.sort((a, b) => a.id - b.id);
    }
    // spread short columns out, up to 3 rows apart
    const gap = Math.min(ROW * 3, (H - 16) / col.length);
    const top = (H - col.length * gap) / 2 + gap / 2;
    col.forEach((n, i) => {
      n.x = colX(d);
      n.y = top + i * gap;
    });
  });
  // inputs' labels end at their node, and outputs' start at theirs, so the values
  // go on the side by the node
  const labels = [...inputs, ...outputs].map((n) => {
    const input = n.kind === "input";
    return { x: n.x + (input ? -9 : 9), y: n.y + 3.5, anchor: input ? "end" : null, text: n.label, value: n.id, valueFirst: !input };
  });
  const edge = (a, b) => {
    const mx = (a.x + b.x) / 2;
    return `M${a.x},${a.y} C${mx},${a.y} ${mx},${b.y} ${b.x},${b.y}`;
  };
  return { nodes, hidden, W, H, labels, edge };
}

// Inputs in a column down the left, close together in their groups (lidar,
// car 0, ...) with one label each, and inputs of their own labelled singly;
// outputs down the right with their labels (and values, when lit up); hidden
// nodes in columns between by depth, each level with its sources. All in
// `height`, the height of the episode beside it, where that leaves room.
function layoutGrouped(net, width, height, withValues) {
  const { nodes, hidden, outDepth, columns } = layers(net);
  const inputs = (columns[0] || []).sort((a, b) => a.id - b.id);
  const outputs = columns[outDepth] || [];
  const groups = inputGroups(inputs, (n) => n.label).map((g) => ({ name: g.name, nodes: g.members }));
  const label = (g) => (g.name != null && g.nodes.length > 1 ? g.name : null);
  const longest = Math.max(...groups.flatMap((g) => (label(g) ? [label(g)] : g.nodes.map((n) => n.label || ""))).map((t) => t.length));
  // as tall as the episode, but never so short that the inputs labelled singly
  // are less than 6px apart and their labels run into each other
  const PADY = 10, H = Math.max(height, 240, 2 * PADY + 6 * (inputs.length + 0.8 * (groups.length - 1)));
  const padL = Math.min(110, longest * 5.6 + 14);
  const padR = Math.min(120, (Math.max(...outputs.map((n) => (n.label || "").length)) + (withValues ? 6 : 0)) * 6.2 + 14);
  const W = Math.max(width, padL + padR + 60);
  // a slot per input, and most of one between groups
  const slot = (H - 2 * PADY) / (inputs.length + 0.8 * (groups.length - 1));
  let y = PADY + slot / 2;
  for (const [i, g] of groups.entries()) {
    if (i) y += 0.8 * slot;
    for (const n of g.nodes) {
      n.x = padL;
      n.y = y;
      y += slot;
    }
  }
  // each deeper column level with its sources, pushed apart where they crowd
  const colX = (d) => padL + (d / outDepth) * (W - padL - padR);
  const place = (col, x, minGap) => {
    for (const n of col) n.order = sourceMean(net, nodes, n, "y", H / 2);
    col.sort((a, b) => a.order - b.order);
    let prev = -Infinity;
    for (const n of col) {
      n.y = Math.max(n.order, prev + minGap, PADY);
      n.x = x;
      prev = n.y;
    }
    // back inside the height, keeping the gaps
    const over = (col.at(-1)?.y ?? 0) - (H - PADY);
    if (over > 0) for (const n of col) n.y -= over;
  };
  for (let d = 1; d < outDepth; d++) if (columns[d]) place(columns[d], colX(d), 12);
  place(outputs, colX(outDepth), 30);
  const labels = [];
  for (const g of groups) {
    if (label(g)) {
      // a group's name beside its span, with a bracket
      const y0 = g.nodes[0].y, y1 = g.nodes.at(-1).y;
      labels.push({ x: padL - 9, y: (y0 + y1) / 2 + 3.5, anchor: "end", text: label(g), bracket: [y0 - 2, y1 + 2, padL - 6] });
    } else {
      for (const n of g.nodes) labels.push({ x: padL - 7, y: n.y + 3, anchor: "end", text: n.label, small: true });
    }
  }
  for (const n of outputs) labels.push({ x: n.x + 9, y: n.y + 3.5, anchor: null, text: n.label, value: n.id, valueFirst: true });
  const edge = (a, b) => {
    const mx = (a.x + b.x) / 2;
    return `M${a.x},${a.y} C${mx},${a.y} ${mx},${b.y} ${b.x},${b.y}`;
  };
  return { nodes, hidden, W, H, labels, edge };
}

// net drawn to width; with a trace (episodes.js traceNetwork), also show(frame),
// which lights it up with what it did at that frame: each node coloured by the
// sign of its output, as strong as the output is against its largest over the
// episode, each edge likewise by what it carried (its source's output times its
// weight), and the labelled nodes' values beside their labels. Networks of more
// than WIDE_INPUTS inputs are drawn grouped and compact, `height` tall
// (layoutGrouped); the rest with every input labelled (layoutAcross).
export function networkView(net, width, trace = null, { height = 480 } = {}) {
  const wide = net.nodes.filter((n) => n.kind === "input").length > WIDE_INPUTS;
  const { nodes, hidden, W, H, labels, edge } = wide
    ? layoutGrouped(net, width, height, Boolean(trace))
    : layoutAcross(net, width, Boolean(trace));

  const svg = h("svg", { class: `net${wide ? " wide" : ""}`, viewBox: `0 0 ${W} ${H}`, height: H });
  const maxW = Math.max(1e-6, ...net.edges.map((e) => Math.abs(e.weight)));
  const edgeEls = [];
  for (const e of net.edges) {
    const a = nodes.get(e.from), b = nodes.get(e.to);
    if (!a || !b) continue;
    const s = Math.abs(e.weight) / maxW;
    const el = h("path", {
      class: "edge",
      d: edge(a, b),
      stroke: e.weight >= 0 ? "var(--s1)" : "var(--s2)",
      "stroke-width": (0.75 + 2.25 * s).toFixed(2),
      opacity: (0.3 + 0.55 * s).toFixed(2),
    });
    el.dataset.from = e.from;
    el.dataset.to = e.to;
    el.edge = e;
    edgeEls.push(el);
    svg.append(el);
  }
  // each node's column in the trace, and its range over the episode
  const col = new Map(net.nodes.map((n, i) => [n.id, i]));
  const range = trace && traceRanges(trace);
  let frame = 0;
  const valueAt = (id) => trace.values[frame * trace.nodes + col.get(id)];
  const nodeEls = [];
  // the hovered node's output in its tip, [element, id], kept up as the episode plays
  let hovered = null;
  for (const n of nodes.values()) {
    const r = n.kind === "hidden" ? 4.5 : wide && n.kind === "input" ? 2.6 : 5;
    const node = h("circle", { class: `node ${n.kind}${trace ? " lit" : ""}`, cx: n.x, cy: n.y, r });
    node.id_ = n.id;
    nodeEls.push(node);
    node.addEventListener("pointerenter", (ev) => {
      for (const el of edgeEls) {
        el.classList.toggle("dim", el.dataset.from != n.id && el.dataset.to != n.id);
      }
      showTip(
        ev.clientX,
        ev.clientY,
        h("div", { class: "head", text: n.label ? `${n.kind} · ${n.label}` : `${n.kind} · node ${n.id}` }),
        h("div", { class: "row" }, h("b", { text: n.activation })),
        n.kind !== "input" && h("div", { class: "row" }, "bias ", h("b", { text: fmt(n.bias) })),
        trace && h("div", { class: "row" }, "output ", (hovered = [h("b", { text: fmt(valueAt(n.id)) }), n.id])[0]),
        trace && h("div", { class: "row" }, "over the episode ", h("b", { text: `${fmt(range.lo[col.get(n.id)])} to ${fmt(range.hi[col.get(n.id)])}` })),
      );
    });
    node.addEventListener("pointerleave", () => {
      edgeEls.forEach((el) => el.classList.remove("dim"));
      hovered = null;
      hideTip();
    });
    svg.append(node);
  }
  const valueEls = [];
  for (const l of labels) {
    const value = trace && l.value != null ? h("tspan", { class: "val" }) : null;
    const parts = l.valueFirst ? [value, value && " ", l.text] : [l.text, value && " ", value];
    const attrs = { class: `lab${l.bracket ? " group" : ""}${l.small ? " small" : ""}`, x: l.x, y: l.y, "text-anchor": l.anchor };
    svg.append(h("text", attrs, ...parts));
    if (l.bracket) {
      const [y0, y1, x] = l.bracket;
      svg.append(h("path", { class: "bracket", d: `M${x + 3},${y0} H${x} V${y1} H${x + 3}` }));
    }
    if (value) valueEls.push([value, l.value]);
  }
  const summary = `${hidden.length} hidden · ${net.edges.length} connections`;
  if (!trace) return { svg, summary, show: null };

  const show = (t) => {
    frame = Math.min(t, trace.frames - 1);
    for (const node of nodeEls) {
      const i = col.get(node.id_);
      node.style.fill = activityColor(valueAt(node.id_), range.lo[i], range.hi[i]);
    }
    for (const el of edgeEls) {
      const e = el.edge;
      const carried = valueAt(e.from) * e.weight;
      const i = col.get(e.from);
      // an edge carries the most at its source's extreme
      const most = Math.max(Math.abs(range.lo[i]), Math.abs(range.hi[i])) * Math.abs(e.weight);
      el.setAttribute("stroke", carried >= 0 ? "var(--s1)" : "var(--s2)");
      el.style.opacity = most > 0 ? (0.06 + (0.84 * Math.abs(carried)) / most).toFixed(3) : 0.06;
    }
    for (const [el, id] of valueEls) el.textContent = fmtValue(valueAt(id));
    if (hovered) hovered[0].textContent = fmt(valueAt(hovered[1]));
  };
  return { svg, summary, show };
}

// each node's least and most output over a trace
function traceRanges(trace) {
  const lo = new Float32Array(trace.nodes).fill(Infinity), hi = new Float32Array(trace.nodes).fill(-Infinity);
  for (let t = 0; t < trace.frames; t++) {
    for (let i = 0; i < trace.nodes; i++) {
      const v = trace.values[t * trace.nodes + i];
      if (v < lo[i]) lo[i] = v;
      if (v > hi[i]) hi[i] = v;
    }
  }
  return { lo, hi };
}

// a node's colour for an output v, of outputs from lo to hi: blue for positive,
// orange for negative, fading to the background at zero
const RGB = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
const [POS_RGB, NEG_RGB] = [BLUE, ORANGE].map(RGB);
// the background a network is drawn on, read when it's first needed
let ZERO_RGB = null;
function activityColor(v, lo, hi) {
  const most = Math.max(Math.abs(lo), Math.abs(hi));
  const u = most > 0 && Number.isFinite(v) ? Math.max(-1, Math.min(1, v / most)) : 0;
  const to = u >= 0 ? POS_RGB : NEG_RGB;
  ZERO_RGB ??= RGB(themeColor("--sg-well", "#faf2de"));
  const mix = ZERO_RGB.map((z, k) => Math.round(z + (to[k] - z) * Math.abs(u)));
  return `rgb(${mix})`;
}

// a value in a fixed width, so labels beside it hold still as it changes
function fmtValue(v) {
  if (!Number.isFinite(v)) return "  –  ";
  const a = Math.abs(v);
  const text = a >= 999.5 ? fmt(v) : a >= 99.95 ? v.toFixed(0) : a >= 9.995 ? v.toFixed(1) : v.toFixed(2);
  return (v < 0 ? "" : "+") + text;
}

// the key under a network lit up: one scale, negative through zero to positive
export function activationKey() {
  return h("span", { class: "act-key" }, "activation", h("span", { class: "dim", text: "−" }), h("i"), h("span", { class: "dim", text: "+" }));
}

// ---------------------------------------------------------------- episodes

// the agents of an episode whose observations it recorded, so whose networks can
// be rerun: one per row of arrays.obs, {row, seat, id}, in the seat
// arrays.obs_seats gives it (its row by default), played by the genome in that
// seat, or by the one genome playing every row (a flock), from players (in seat
// order, ids or {id})
export function obsRows(arrays, players) {
  if (!arrays.obs) return [];
  const ids = players.map((p) => (typeof p === "object" ? p.id : p));
  const count = arrays.obs.shape.length > 2 ? arrays.obs.shape[1] : 1;
  const seats = arrays.obs_seats ? [...arrays.obs_seats.data] : [...Array(count).keys()];
  // (an export can keep only some seats' rows of a game of several, with
  // obs_seats saying which, so a row's player is the one in its seat)
  const id = (seat, row) => (ids.length === count ? ids[row] : ids.length === 1 ? ids[0] : ids[seat] ?? null);
  return seats.map((seat, row) => ({ row, seat, id: id(seat, row) }));
}

// the episode's observations in one row, (frames, inputs)
export function obsOf(arrays, row) {
  const obs = arrays.obs;
  if (obs.shape.length === 2) return obs;
  const [frames, , inputs] = obs.shape;
  const data = new Float32Array(frames * inputs);
  for (let t = 0; t < frames; t++) data.set(obs.at(t).at(row).data, t * inputs);
  return new NdArray(data, [frames, inputs]);
}

// a player, with what each frame drawn goes to: the network lit up beside it
// (player.netFrame) and the names under a race's cars (player.namesFrame)
export function listen(player) {
  player.onFrame = (frame) => {
    player.netFrame?.(frame);
    player.namesFrame?.(frame);
  };
  return player;
}

// which seat each player of a game had, in the renderers' colours: the sides of a
// two-player game, or a race's places on the grid, each car a team in its livery
// (f1tenth.js LIVERIES), with an edge so the light cars show
const LIVERIES = [
  ["Precision", "#bec3c8"],
  ["Rabbit Racing", "#ff7800"],
  ["Orbital", "#5f2daa"],
  ["Richards", "#004b2d"],
  ["Vettelli", "#cd000f"],
  ["Blue Eagle", "#194bc3"],
  ["Kessler", "#1e1e20"],
  ["Sakura", "#f58cb9"],
  ["Svea", "#ffcd00"],
  ["Monarch", "linear-gradient(90deg, #78142d 50%, #cda532 50%)"],
  ["Riviera", "#0096a0"],
];
const SEATS = {
  f1tenth_field: (seat) => SEATS.f1tenth(seat),
  f1tenth: (seat) => {
    const [team, color] = LIVERIES[seat % LIVERIES.length];
    return { name: `P${seat + 1} ${team}`, team, style: `background:${color};box-shadow:inset 0 0 0 1px var(--edge)` };
  },
};
const SIDES = [
  { name: "left", style: "background:var(--s1)" },
  { name: "right", style: "background:var(--s2)" },
];
export const seatOf = (env, seat) => (SEATS[env] ? SEATS[env](seat) : SIDES[seat]);
// what the environments' rewards are measured in
export const REWARD_UNITS = { f1tenth: " m", f1tenth_field: " m" };

// a player of a game, marked with its seat's colour in the picture, and with its
// reward over the game if the run recorded it
export function seatPlayer(who, seat, env, reward) {
  const { name, style } = seatOf(env, seat);
  const score = reward == null ? [] : [h("span", { class: "seat", text: `${reward.toFixed(1)}${REWARD_UNITS[env] || ""}` })];
  return h("span", { class: "ep-player" }, h("i", { class: "swatch", style }), who, h("span", { class: "seat", text: name }), ...score);
}

// players side by side, "a vs b vs c"
export function matchup(players) {
  const parts = players.flatMap((p, i) => (i ? [h("span", { class: "dim", text: "vs" }), p] : [p]));
  return h("div", { class: "ep-games" }, h("span", { class: "ep-match" }, ...parts));
}

// the side the policy plays in a test game against an environment's built-in
// baseline: evojax's single-player slimevolley gives it the right
export const BASELINE_SEAT = { slimevolley: 1 };
// races against a field of bots: the tested car is drawn in the first seat's
// colours wherever on the grid it started, and the bots each in another team's
export const BOT_RACES = new Set(["f1tenth"]);
// races between the generation's fittest, in fitness order on the grid
export const FIELD_RACES = new Set(["f1tenth_field"]);

// ---------------------------------------------------------------- shared views

// net drawn into a card ({body, foot}), and with `activity` ({arrays, row, player}),
// lit up by what it did with the episode's observations in that row, at the
// player's frame; a grouped network as tall as the episode beside it (`beside`, a
// player's element, the activity's by default)
export function drawNetwork(card, net, activity = null, beside = null) {
  const trace = activity && traceNetwork(net, obsOf(activity.arrays, activity.row.row));
  const episode = (beside ?? activity?.player.el)?.querySelector("canvas");
  const height = episode?.clientHeight || undefined;
  const { svg, summary, show } = networkView(net, card.body.clientWidth - 22, trace?.error ? null : trace, { height });
  card.body.replaceChildren(svg);
  const legend = show && activationKey();
  card.foot.replaceChildren(h("div", { class: "net-foot" }, h("span", { text: summary }), legend, trace?.error && h("span", { class: "dim", text: trace.error })));
  if (activity) {
    activity.player.netFrame = show || null;
    show?.(activity.player.frame);
  }
}

// A link to a member's page, which `open(id, at)` opens: on the population tab, `at`
// ({step, game}) one of its games, e.g. the one it played with the member whose
// page it was opened from.
export function memberLink(open, id, { class: cls, title = null, at = null }, ...children) {
  return h(
    "a",
    {
      class: cls,
      href: "#",
      title,
      onclick: (e) => {
        e.preventDefault();
        hideTip();
        open(id, at);
      },
    },
    ...children,
  );
}

export function genomeLink(open, id, name, at = null) {
  return memberLink(open, id, { class: "glink", at }, nameEl(name));
}

// In a race whose view can say where each car's card is in its strip (f1tenth.js
// slots), each car's member named under its card, in its species' colour, following
// it as the cards shuffle: the followed car's in bold, and a link to the member's
// page (opened `at` an epoch and game) but for `self`, the member whose page it is,
// in bold. players are [{id, name, birth_species, reward}]. Returns whether it named
// them.
export function carNames(view, player, players, { open, self = null, at = null }) {
  if (!view.slots || players.length !== view.cars) return false;
  const chips = players.map((p) => {
    const species = p.birth_species;
    // its whole name on one line, in type sized to fill its card (fit, below)
    const name = p.name || `#${p.id}`;
    const who = h("span", { class: "who", text: name, style: species != null ? `color:${speciesColor(species)}` : null });
    const title = `${name}${p.reward != null ? ` · ${p.reward.toFixed(1)} m` : ""}`;
    if (p.id === self) return h("span", { class: "car-name self", title }, who);
    return memberLink(open, p.id, { class: "car-name", title, at }, who);
  });
  for (const chip of chips) chip.style.width = `${100 / view.cars}%`;
  const row = h("div", { class: "car-names" }, chips);
  // as wide as the race above it, however wide that's drawn, each name in type that
  // fills its card's width, worked out again when the race's width changes
  const canvas = player.el.querySelector("canvas");
  const measure = document.createElement("canvas").getContext("2d");
  let fitted = 0;
  const fit = () => {
    if (!canvas.clientWidth || canvas.clientWidth === fitted) return;
    fitted = canvas.clientWidth;
    row.style.width = `${fitted}px`;
    // the card, less the chip's padding (the gap between names)
    const style = getComputedStyle(chips[0]);
    const room = fitted / view.cars - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight);
    for (const chip of chips) {
      const who = chip.querySelector(".who");
      // in bold, so the followed car's name fits too
      measure.font = `700 100px ${getComputedStyle(who).fontFamily}`;
      const perPx = measure.measureText(who.textContent).width / 100;
      who.style.fontSize = `${Math.min(12, room / perPx).toFixed(2)}px`;
    }
  };
  const place = (t) => {
    fit();
    view.slots(t).forEach((slot, seat) => {
      chips[seat].style.left = `${(slot / view.cars) * 100}%`;
      chips[seat].classList.toggle("followed", seat === player.seat);
    });
  };
  // on the page before it's first placed, so the names' type can be measured
  player.el.insertBefore(row, player.el.querySelector(".player-controls"));
  player.namesFrame = place;
  place(player.frame);
  return true;
}

// opens a member's page on the population tab (population.js), `at` an epoch of its
// life and one of its games then ({step, game}), kept in the page's address as
// "<step>.<game>"
export function opener(host) {
  return (id, at = null) =>
    host.navigate({
      tab: "Population",
      state: { member: String(id), at: at ? [at.step, at.game].filter((v) => v != null).join(".") : null },
    });
}
