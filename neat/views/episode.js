// The renderer for "turbo-neat/episode" entries: a test's episode (neat/monitor.py
// Episode), played beside the network of the agent picked in it (the first one with
// observations, or the one clicked), lit up as it plays by rerunning the network on
// what the agent saw. A classifier's test is a still of its predictions, drawn over
// the decision surface of its network across the whole plane. Under it, who played:
// each named, with a link to their page on the population tab.
//
// The entry's attrs say the env (which picks the renderer in renderers.js) and its
// players, [{id, birth_species, reward}], one per seat.

import { h } from "./dom.js";
import { episodePlayer } from "./episodes.js";
import { alias } from "./names.js";
import { RENDERERS } from "./renderers.js";
import { WIDE_INPUTS } from "./groups.js";
import { RunData } from "./run.js";
import { surfaceView } from "./surface.js";
import {
  BASELINE_SEAT, BOT_RACES, FIELD_RACES, REWARD_UNITS, activationKey, carNames, drawNetwork, genomeLink, listen, matchup,
  networkView, obsRows, opener, seatOf, seatPlayer, styles, swatch, w,
} from "./ui.js";

export async function render({ el, data, run, host }) {
  await styles(el);
  const open = opener(host);
  const runData = new RunData(host, run);
  await runData.refresh();
  // networks big enough to go in a column beside a larger episode
  const wide = (run.config?.genome_config?.input_size ?? 0) > WIDE_INPUTS;
  let shown = null;

  // a genome's network in the entry's epoch, once the run's entries have it
  async function network(id, step) {
    if (!runData.entryAt("networks", step)) await runData.refresh();
    return runData.network(id, step);
  }

  async function show(entry) {
    shown = entry;
    const body = h("div", { class: "media-body" });
    const who = h("div");
    el.replaceChildren(body, who);
    const env = entry.attrs?.env;
    const players = (entry.attrs?.players ?? []).map((p) => ({ ...p, name: p.birth_species != null ? alias(p.id, p.birth_species) : null }));
    who.replaceChildren(...playerLine(env, entry.step, players));
    const render = RENDERERS[env];
    let arrays;
    try {
      if (!render) throw new Error(`no renderer for ${env}`);
      arrays = await runData.episode(entry);
    } catch (e) {
      if (shown === entry) body.replaceChildren(h("div", { class: "media-error", text: `couldn't show this episode: ${e.message}` }));
      return;
    }
    if (shown !== entry) return;
    const net = { body: h("div", { class: "ep-net" }), foot: h("div") };

    // a classifier's test is a still of its predictions; with its network, the
    // decision surface it draws over the whole plane, which lights the network up
    // for whatever point is under the pointer
    if (env === "classification_2d" && players[0]) {
      const found = await network(players[0].id, entry.step);
      if (shown !== entry) return;
      if (found) {
        const surface = surfaceView(arrays, found);
        if (!surface.error) {
          body.replaceChildren(h("div", { class: "ep-grid" }, surface.el, h("div", {}, net.body, net.foot)));
          requestAnimationFrame(() => {
            const { svg, summary, show } = networkView(found, net.body.clientWidth - 22, surface.trace);
            net.body.replaceChildren(svg);
            net.foot.replaceChildren(h("div", { class: "net-foot" }, h("span", { text: summary }), activationKey(), h("span", { class: "dim", text: "hover the plane" })));
            surface.onPoint = show;
            show(surface.frame);
          });
          return;
        }
      }
    }

    let rows = obsRows(arrays, players).filter((r) => r.id != null);
    // an episode without its observations: each player's network beside it, still
    const still = !rows.length;
    if (still) {
      rows = FIELD_RACES.has(env)
        ? players.map((p, seat) => ({ seat, id: p.id }))
        : players.length === 1
          ? [{ seat: BASELINE_SEAT[env] ?? null, id: players[0].id }]
          : [];
    }
    // a race between the epoch's fittest is seen from a car picked at random (the
    // leader's is just one view of it); anything else from its first agent
    const start = FIELD_RACES.has(env) ? rows[Math.floor(Math.random() * rows.length)] : rows[0];
    const view = render(arrays);
    const player = listen(episodePlayer(view, { seat: start?.seat ?? null }));
    carNames(view, player, players, { open, at: { step: entry.step } });
    if (!rows.length) {
      body.replaceChildren(player.el);
      return;
    }
    // full screen together
    player.fullEl = h("div", { class: `ep-grid${wide ? " wide" : ""}` }, player.el, h("div", {}, net.body, net.foot));
    body.replaceChildren(player.fullEl);
    const pick = (seat) => {
      const row = rows.find((r) => r.seat === seat);
      if (!row) return false;
      if (seat != null) player.setSeat(seat);
      network(row.id, entry.step).then((found) => {
        if (shown !== entry || player.seat !== seat) return;
        if (found) drawNetwork(net, found, still ? null : { arrays, row, player }, player.el);
        else if (!still) net.body.replaceChildren(h("div", { class: "media-error", text: "no network logged for it" }));
      });
      return true;
    };
    player.onSeat = pick;
    requestAnimationFrame(() => pick(start.seat));
  }

  // the episode is of the genomes the run's test picked; name them, and in a game
  // against a built-in baseline or bots, who played which side
  function playerLine(env, step, players) {
    if (FIELD_RACES.has(env)) {
      // the field's members are named under their cars in the strip (carNames)
      if (players.length) return [];
      const text = `the ${w.step}'s fittest racing each other, P1 the fittest`;
      return [h("div", { class: "ep-games" }, h("span", { class: "ep-player" }, h("span", { class: "dim", text })))];
    }
    const p = players[0];
    if (!p) return [];
    const name = h("b", {}, p.name ? genomeLink(open, p.id, p.name, { step }) : `#${p.id}`);
    if (BOT_RACES.has(env)) {
      const score = p.reward == null ? [] : [h("span", { class: "seat", text: `${p.reward.toFixed(1)}${REWARD_UNITS[env] || ""}` })];
      const policy = h("span", { class: "ep-player" }, h("i", { class: "swatch", style: seatOf(env, 0).style }), name, ...score);
      return [matchup([policy, h("span", { class: "ep-player" }, h("span", { text: "bots" }))])];
    }
    const seat = BASELINE_SEAT[env];
    if (seat === undefined) {
      return [h("div", { class: "ep-games" }, h("span", { class: "ep-player" }, p.birth_species != null && swatch(p.birth_species), name))];
    }
    const sides = [seatPlayer(name, seat, env), seatPlayer(h("span", { text: "baseline" }), 1 - seat, env)];
    if (seat === 1) sides.reverse();
    return [matchup(sides)];
  }

  await show(data);
  return {
    update(change) {
      if (change.data && change.data.file !== shown?.file) show(change.data);
    },
  };
}
