// the colours episodes are drawn in, for renderers.js, f1tenth.js and descent.js

// The page's theme (SPEC.md §7.5), which the frontend sets on the frame's root before
// a view's modules load, read once as "#rrggbb"; the parchment the views were drawn in
// where a variable isn't set. The shades between the theme's colours are mixed from
// them, as style.css mixes its own.
const css = getComputedStyle(document.documentElement);
const probe = document.createElement("canvas").getContext("2d");
function theme(name, fallback) {
  const value = css.getPropertyValue(name).trim();
  if (!value) return fallback;
  probe.fillStyle = fallback;
  probe.fillStyle = value;
  return probe.fillStyle.startsWith("#") ? probe.fillStyle : fallback;
}
// `a` with a share `t` of `b`
function mix(a, b, t) {
  const rgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
  const [x, y] = [rgb(a), rgb(b)];
  return `#${x.map((v, i) => Math.round(v + (y[i] - v) * t).toString(16).padStart(2, "0")).join("")}`;
}

export const PANEL = theme("--sg-panel", "#f5e8cf");
export const WELL = theme("--sg-well", "#faf2de");
export const EDGE = theme("--sg-edge", "#cdb188");
export const EDGE_SOFT = mix(EDGE, PANEL, 0.4);
export const INK = theme("--sg-fg", "#3f2606");
export const SUNKEN = mix(PANEL, INK, 0.12);
export const DIM = theme("--sg-dim", "#75592f");
export const MID = mix(INK, DIM, 0.3);
export const FAINT = theme("--sg-faint", "#a58a5e");
export const ACCENT = theme("--sg-accent", "#8f5c14");
export const BLUE = theme("--sg-s1", "#1263cc");
export const ORANGE = theme("--sg-s2", "#c2541b");
// the agent whose network is shown, ringed in this
export const PICKED = theme("--sg-s3", "#0f8f6a");
