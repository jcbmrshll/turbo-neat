// The population: the leaderboard of the epoch the page shows, in a panel that folds
// to a strip at the side, and a tab per member opened from it (or from anywhere a
// member is named), with its record, its episode beside its network, its line of
// descent, its lineage and its offspring.
//
// A view (SPEC.md §7) filling its tab. Everything comes from the run's members
// stream (lineage.js) and its files (run.js), through host. The member shown, the
// epoch and game it was opened on, and the species the leaderboard shows are kept in
// the page's address (location.state: member, at, species), so other views open
// them with host.navigate; the tabs open are kept per run as a preference.

import { descentView } from "./descent.js";
import { h } from "./dom.js";
import { episodePlayer } from "./episodes.js";
import { WIDE_INPUTS } from "./groups.js";
import { speciesAlias } from "./names.js";
import { RENDERERS } from "./renderers.js";
import { RunData } from "./run.js";
import {
  carNames, drawNetwork, fmt, genomeLink, hideTip, listen, matchup, nameEl, obsRows, seatPlayer, selfCross, showTip,
  speciesColor, styles, swatch, w,
} from "./ui.js";

const BOARD_LIMIT = 50;

// "<step>.<game>" (location.state.at) as {step, game}
function parseAt(text) {
  if (!text) return null;
  const [step, game] = text.split(".").map(Number);
  return Number.isInteger(step) ? { step, game: Number.isInteger(game) ? game : null } : null;
}

export async function render({ el, run, host }) {
  await styles(el);
  const loc = await host.location();
  const tabsKey = `tabs:${run.id}`;
  const state = {
    run,
    // the epoch the leaderboard shows, or null to follow the latest
    epoch: loc.step,
    board: null,
    boardScope: "alive",
    // the species the leaderboard shows, or null for all of them
    boardSpecies: loc.state.species != null ? Number(loc.state.species) : null,
    // the panel open, or folded to a strip at the side
    boardOpen: Boolean(await host.getPref("boardOpen")),
    // the open member tabs, in order, and the one shown: a genome id, or null
    tabs: [],
    activeTab: null,
    // the game the member shown was opened on (location.state.at)
    at: loc.state.at ?? null,
  };
  let dead = false;
  const data = new RunData(host, run, { lineage: true });
  const lineage = data.lineage;
  // whether the run's networks are drawn compact, in a column beside a larger episode
  const wideNets = () => (state.run.config?.genome_config?.input_size ?? 0) > WIDE_INPUTS;

  const main = h("div", { class: "nd-main" });
  const boardEl = h("aside", { class: "nd-board" });
  const layout = h("div", { class: "nd-layout" }, main, boardEl);
  el.replaceChildren(layout);
  el.classList.add("nd-fill");
  const tabbar = h("nav", { class: "tabs" });
  const panels = h("div");
  const empty = h("div", { class: "tab-panel" }, h("div", { class: "card loading", text: "tracing…" }));
  main.replaceChildren(h("div", { class: "page" }, h("div", { class: "topbar" }, tabbar), empty, panels));

  // a member opened: its tab, on the epoch and game `at` says
  const open = (id, at = null) =>
    host.navigate({ state: { member: String(id), at: at ? [at.step, at.game].filter((v) => v != null).join(".") : null } });

  // ------------------------------------------------------------ leaderboard

  function pollBoard() {
    if (!lineage.latest) return;
    state.board = lineage.leaderboard({ scope: state.boardScope, limit: BOARD_LIMIT, species: state.boardSpecies, step: state.epoch });
    renderBoard();
  }

  function setBoardSpecies(species) {
    host.navigate({ state: { species: species == null ? null : String(species) } });
  }

  function renderBoard() {
    const board = state.board;
    const has = board && board.step != null;
    layout.classList.toggle("has-board", Boolean(has));
    // with no member shown, there's nothing to fold it away for
    layout.classList.toggle("board-shut", Boolean(has && !state.boardOpen && state.activeTab != null));
    // with no member tabs, the leaderboard has the view to itself
    layout.classList.toggle("board-only", Boolean(has && !state.tabs.length));
    if (!has) {
      boardEl.replaceChildren();
      return;
    }
    const allTime = state.boardScope === "all";
    const toggle = (on, text, title, onclick) => h("button", { class: on ? "on" : null, text, title, onclick });
    const scopes = h("span", { class: "scrub" },
      [["alive", `this ${w.step}`], ["all", "all time"]].map(([value, text]) =>
        toggle(state.boardScope === value, text, null, () => {
          state.boardScope = value;
          pollBoard();
        })));
    // the species there are, biggest first; one picked that has since died out stays
    // in the list, with no members
    const choices = [...board.species];
    const picked = state.boardSpecies;
    if (picked != null && !choices.some((s) => s.id === picked)) choices.push({ id: picked, name: speciesAlias(picked), members: 0 });
    const filter = h("span", { class: "scrub" },
      picked != null && swatch(picked),
      h("select", {
        class: picked != null ? "on" : null,
        title: allTime ? "the species each was in when last seen" : "the species each is in",
        onchange: (e) => setBoardSpecies(e.target.value === "" ? null : Number(e.target.value)),
      },
      h("option", { value: "", text: `all species (${board.species.length})` }),
      choices.map((s) => h("option", { value: s.id, text: `${s.name} · ${s.members}`, selected: s.id === picked }))));
    const head = h("tr", {},
      h("th", { class: "rank", text: "#" }),
      h("th", { text: "individual" }),
      h("th", { class: "num", text: "fitness", title: `fitness in its latest ${w.step}` }),
      allTime && h("th", { class: "num", text: "born", title: "the generation it was born into: the epoch it joined the population" }),
      h("th", { class: "num", text: "epochs", title: `${w.steps} in the population` }),
      h("th", { class: "num", text: "offspring" }));
    const opened = new Set(state.tabs.map((t) => t.id));
    const rows = board.rows.map((r, i) =>
      h("tr", {
        class: ["row", r.id === state.activeTab && "sel", opened.has(r.id) && "open", !r.alive && "gone"].filter(Boolean).join(" "),
        title: `${r.name} · ${r.species_name} · generation ${r.born}, ${r.alive ? `alive since ${w.step} ${r.born}` : `alive ${w.steps} ${r.born}–${r.last}`}`,
        onclick: () => open(r.id),
      },
      h("td", { class: "rank", text: i + 1 }),
      h("td", { class: "who" }, swatch(r.birth_species), nameEl(r.name)),
      h("td", { class: "num", text: fmt(r.fitness) }),
      allTime && h("td", { class: "num", text: r.born }),
      h("td", { class: "num", text: r.age }),
      h("td", { class: "num", text: r.offspring })));
    if (!rows.length) {
      const who = speciesAlias(picked);
      rows.push(h("tr", {}, h("td", { class: "dim", colspan: 6, text: `no ${who} ${allTime ? "yet" : `in this ${w.step}`}` })));
    }
    // the table keeps its scroll from one epoch to the next, folded or not
    if (!boardEl.firstChild) {
      boardEl.append(
        h("div", { class: "bp-head" }),
        h("div", { class: "bp-table" }),
        h("button", { class: "bp-strip", title: "show the population", onclick: () => setBoardOpen(true) }),
      );
    }
    const [top, wrap, strip] = boardEl.children;
    strip.replaceChildren(h("span", { class: "fold", text: "‹" }), h("span", { class: "stitle", text: `Population · ${board.population}` }));
    // rebuilding the species list while it's open would close it
    const choosing = top.contains(document.activeElement) && document.activeElement.tagName === "SELECT";
    top.replaceChildren(
      h("div", { class: "bp-title" },
        h("div", { class: "stitle", text: "Population" }),
        state.activeTab != null && h("button", { class: "fold", text: "›", title: "fold the population away", onclick: () => setBoardOpen(false) })),
      h("div", { class: "bp-sub", text: `${w.step} ${board.step} · ${board.population} members` }),
      choosing ? top.querySelector(".bp-controls") : h("div", { class: "bp-controls" }, scopes, filter),
    );
    const scrolled = wrap.scrollTop;
    wrap.replaceChildren(h("table", { class: "board" }, h("thead", {}, head), h("tbody", {}, rows)));
    wrap.scrollTop = scrolled;
  }

  function setBoardOpen(on) {
    state.boardOpen = on;
    host.setPref("boardOpen", on);
    renderBoard();
  }

  // ------------------------------------------------------------ tabs

  // Each member opened gets a tab of its own, which keeps its place (the epoch and
  // game it shows, how far down it's scrolled) while others are shown.

  const activeTab = () => state.tabs.find((t) => t.id === state.activeTab) || null;

  function tabsChanged() {
    host.setPref(tabsKey, state.tabs.map((t) => ({ id: t.id, name: t.name })));
  }

  function addTab(id, name) {
    let tab = state.tabs.find((t) => t.id === id);
    if (!tab) {
      tab = {
        id,
        name: name || null,
        individual: null,
        // the epoch of its life the network and episode cards show (pinned to its
        // latest when first shown), and the game shown when it was opened on one (by
        // the game's index), rather than its own
        step: null,
        game: null,
        // network and episode data read, by "<kind>@<step>"
        data: {},
        cards: null,
        scroll: 0,
        stale: true,
        el: h("div", { class: "tab-panel", hidden: true }),
      };
      state.tabs.push(tab);
      panels.append(tab.el);
      tabsChanged();
    }
    return tab;
  }

  // show a member's tab, opening it if need be (null: none); `at` ({step, game}) turns
  // it to one of its games
  function showTab(id, at = null) {
    if (dead) return;
    hideTip();
    if (id != null) {
      const tab = addTab(id, data.nameOf(id));
      if (at) {
        tab.step = at.step;
        tab.game = at.game;
        tab.cards && (tab.cards.episode.shown = null);
      }
    }
    // each tab comes back to where it was scrolled
    const leaving = activeTab();
    if (leaving) leaving.scroll = main.scrollTop;
    state.activeTab = id;
    empty.hidden = id != null || state.tabs.length > 0 || Boolean(lineage.latest);
    for (const t of state.tabs) t.el.hidden = t.id !== id;
    renderTabs();
    if (state.board) renderBoard();
    const tab = activeTab();
    if (tab) {
      renderMember(tab);
      if (tab.stale || at) pollMember(tab);
    }
    main.scrollTop = tab ? tab.scroll : 0;
  }

  function closeTab(id) {
    const i = state.tabs.findIndex((t) => t.id === id);
    if (i < 0) return;
    const [tab] = state.tabs.splice(i, 1);
    tab.el.remove();
    tabsChanged();
    if (state.activeTab === id) {
      // the tab to its left, or none
      const next = state.tabs[i - 1]?.id ?? state.tabs[i]?.id ?? null;
      host.navigate({ state: { member: next == null ? null : String(next), at: null } });
    } else {
      renderTabs();
      if (state.board) renderBoard();
    }
  }

  function renderTabs() {
    tabbar.hidden = !state.tabs.length;
    tabbar.replaceChildren(
      ...state.tabs.map((t) => {
        const species = t.individual?.birth_species;
        const label = h("span", {}, species != null && swatch(species), t.name ? nameEl(t.name) : `#${t.id}`);
        return h("div", {
          class: `tab${t.id === state.activeTab ? " on" : ""}`,
          title: `#${t.id}`,
          onclick: () => open(t.id),
          // middle click closes, like a browser tab
          onauxclick: (e) => e.button === 1 && closeTab(t.id),
        },
        label,
        h("button", {
          class: "x",
          title: "close",
          text: "×",
          onclick: (e) => {
            e.stopPropagation();
            closeTab(t.id);
          },
        }));
      }),
    );
  }

  // ------------------------------------------------------------ member tab

  async function pollMember(tab) {
    let ind = lineage.individual(tab.id);
    if (ind) ind = { ...ind, returns: await data.returns(tab.id).catch(() => null) };
    else ind = { missing: true, id: tab.id };
    if (dead || !state.tabs.includes(tab)) return;
    tab.stale = false;
    // a new epoch changes little about most members; skip redrawing when nothing did
    if (JSON.stringify(ind) === JSON.stringify(tab.individual)) return;
    const named = !tab.individual;
    tab.individual = ind;
    if (ind.name && ind.name !== tab.name) {
      tab.name = ind.name;
      tabsChanged();
    }
    if (named) renderTabs();
    if (tab.id === state.activeTab) renderMember(tab);
  }

  function renderMember(tab) {
    const ind = tab.individual;
    if (!ind) {
      tab.el.replaceChildren(h("div", { class: "card loading", text: "tracing…" }));
      return;
    }
    if (ind.missing) {
      tab.el.replaceChildren(h("div", { class: "card loading", text: `no genome #${ind.id} in this run` }));
      return;
    }
    const sep = () => h("span", { class: "sep", text: "·" });
    const nameOf = (id) => ind.pedigree?.find((n) => n.id === id)?.name ?? data.nameOf(id);
    const link = (id) => (nameOf(id) ? genomeLink(open, id, nameOf(id)) : h("span", { text: `#${id}` }));
    const [parent, mate] = ind.parents || [null, null];
    const parentage =
      parent == null
        ? null
        : parent < 0
          ? h("span", { text: "founder" })
          : h("span", {}, "offspring of ", link(parent), mate >= 0 && mate !== parent && [" × ", link(mate)]);
    const tile = (lab, val) => h("div", { class: "tile" }, h("div", { class: "lab", text: lab }), h("div", { class: "val", text: val }));
    // its reward in every episode it played for its fitness, over its life; runs that
    // didn't log them just have its latest fitness
    const ret = ind.returns;
    const fitness = ret
      ? h("div", { class: "tile" },
          h("div", {
            class: "lab",
            text: `fitness · ${ret.episodes} episodes`,
            title: `every episode it played for its fitness, over ${ret.epochs} ${ret.epochs === 1 ? w.step : w.steps}`,
          }),
          h("div", { class: "stats" }, ["mean", "median", "max", "min", "stddev"].flatMap((k) => [h("span", { class: "k", text: k }), h("span", { class: "v", text: fmt(ret[k]) })])))
      : tile("fitness", fmt(ind.fitness));

    const head = h("div", { class: "card ind" },
      h("div", { class: "ind-head" }, swatch(ind.birth_species), h("h2", {}, nameEl(ind.name)), h("span", { class: "gid", text: `#${ind.id}` })),
      h("div", { class: "ind-meta" },
        h("span", { text: ind.species_name }),
        ind.species != null && ind.species !== ind.birth_species && h("span", { class: "dim", text: `(born ${speciesAlias(ind.birth_species)})` }),
        sep(),
        h("span", { text: `generation ${ind.born}${ind.alive ? ", alive" : ""}` }),
        parentage && sep(),
        parentage));
    const age = ind.age ?? ind.last - ind.born + 1;
    const share = ind.population ? ` (${Math.round((100 * ind.descendants) / ind.population)}%)` : "";
    const tiles = h("div", { class: "tiles" },
      fitness,
      tile(`${w.steps} alive · ${age}`, ind.last > ind.born ? `${ind.born}–${ind.last}` : `${ind.born}`),
      tile("offspring", ind.offspring),
      ind.descendants != null && tile("living descendants", `${ind.descendants}${share}`));

    const pedBody = h("div", { class: "ped-scroll" });
    // it keeps its place counted from the right, where the member is, when the panel
    // changes width (as when the leaderboard comes in)
    let fromRight = 0;
    pedBody.addEventListener("scroll", () => (fromRight = pedBody.scrollWidth - pedBody.clientWidth - pedBody.scrollLeft));
    new ResizeObserver(() => (pedBody.scrollLeft = pedBody.scrollWidth - pedBody.clientWidth - fromRight)).observe(pedBody);
    const pedigree = h("div", { class: "card" },
      h("div", { class: "card-hdr" }, h("span", { class: "title", text: "lineage" })),
      pedBody,
      h("div", { class: "legend ped-legend" },
        [
          ["line", "line of descent"],
          ["primary", "stronger parent"],
          ["mate", "weaker parent"],
          ["primary self", "self-cross"],
        ].map(([cls, text]) => h("span", { class: "key" }, h("svg", { class: "ped-key", width: 20, height: 8 }, h("path", { class: `edge ${cls}`, d: "M1,4H19" })), text))));

    // pinned when first shown, so the cards don't change under the reader as epochs
    // go by
    if (tab.step == null) tab.step = ind.last;
    const cards = memberCards(tab);

    const kids = ind.offspring_list;
    const offspring =
      kids.length > 0 &&
      h("div", { class: "card" },
        h("div", { class: "card-hdr" }, h("span", { class: "title", text: `offspring · ${ind.offspring}, fittest first` })),
        h("div", { class: "chips" },
          kids.map((c) => h("span", { class: `chip${c.alive ? "" : " gone"}` }, swatch(c.birth_species), genomeLink(open, c.id, c.name), h("span", { class: "dim", text: fmt(c.best) }))),
          ind.offspring > kids.length && h("span", { class: "dim", text: `and ${ind.offspring - kids.length} more` })));

    const scrolled = main.scrollTop;
    tab.el.replaceChildren(...[head, tiles, h("div", { class: "lineage-grid" }, cards.episode.el), cards.descent.el, pedigree, offspring].filter(Boolean));
    if (tab.id === state.activeTab) main.scrollTop = scrolled;
    loadMemberCards(tab);
    requestAnimationFrame(() => {
      pedBody.replaceChildren(pedigreeView(ind, pedBody.clientWidth));
      // the member itself is on the right; start there
      pedBody.scrollLeft = pedBody.scrollWidth;
    });
  }

  // the member's episode and network, in the epoch tab.step, and its line of descent.
  // Made once per tab and kept across redraws, so an episode that's playing isn't
  // restarted by every new epoch; hidden for runs that didn't log them
  function memberCards(tab) {
    if (tab.cards) return tab.cards;
    const card = () => {
      const c = { hdr: h("div", { class: "card-hdr" }), body: h("div", { class: "media-body" }), foot: h("div"), shown: null };
      c.el = h("div", { class: "card" }, c.hdr, c.body, c.foot);
      c.el.hidden = true;
      return c;
    };
    tab.cards = { episode: card(), descent: card() };
    // the episode and the network in one card, like the run's test episode: the
    // episode (card.shows, a player once it's loaded) beside the network
    // (card.network, drawn into card.net), or whichever there is
    const episode = tab.cards.episode;
    episode.net = { body: h("div", { class: "ep-net" }), foot: h("div") };
    episode.netEl = h("div", {}, episode.net.body, episode.net.foot);
    episode.grid = h("div", { class: "ep-grid" });
    episode.body.append(episode.grid);
    return tab.cards;
  }

  function loadMemberCards(tab) {
    loadNetwork(tab, tab.cards.episode);
    loadEpisodes(tab, tab.cards.episode);
    loadDescent(tab, tab.cards.descent);
  }

  // the member's episode card with what it has of the episode and network
  function placeMember(tab, card) {
    const parts = [card.shows, card.network && card.netEl].filter(Boolean);
    card.el.hidden = !parts.length;
    // (moved only when they change, so a player that's playing carries on)
    const kids = card.grid.children;
    if (kids.length !== parts.length || parts.some((part, i) => kids[i] !== part)) card.grid.replaceChildren(...parts);
    // a wide network goes in a column beside the episode
    card.grid.classList.toggle("wide", parts.length > 1 && wideNets());
    if (card.player) card.player.fullEl = card.network ? card.grid : null;
    const step = card.shows ? card.episodeStep : tab.step;
    card.hdr.replaceChildren(h("span", { class: "title", text: card.shows ? "sample episode" : "network" }), h("span", { class: "spacer" }), h("span", { class: "latest", text: `${w.step} ${step}` }));
  }

  // the member's network or episodes ("network" or "episodes") in tab.step: null if
  // there are none, undefined if the reader moved on while reading
  async function memberData(tab, kind) {
    const step = tab.step;
    const key = `${kind}@${step}`;
    if (!tab.data[key]) {
      const found = await (kind === "network" ? data.network(tab.id, step) : data.memberEpisodes(tab.id, step));
      if (found) tab.data[key] = found;
      if (dead || !state.tabs.includes(tab) || step !== tab.step) return undefined;
      return found;
    }
    return tab.data[key];
  }

  async function loadNetwork(tab, card) {
    const net = await memberData(tab, "network");
    if (net === undefined) return;
    card.network = net;
    placeMember(tab, card);
    if (net) requestAnimationFrame(() => linkMember(tab));
  }

  // the member's network, lit up by what it did at each frame of its episode when the
  // episode recorded its observations
  function linkMember(tab) {
    const { episode } = tab.cards;
    if (!episode.network) return;
    const player = episode.player;
    const row = player && episode.rows.find((r) => r.id === tab.id && r.seat === player.seat);
    drawNetwork(episode.net, episode.network, row ? { arrays: episode.arrays, row, player } : null);
  }

  async function loadEpisodes(tab, card) {
    const eps = await memberData(tab, "episodes");
    if (eps === undefined) return;
    if (!eps?.episodes.length) {
      Object.assign(card, { shows: null, player: null, shown: null });
      card.foot.replaceChildren();
      placeMember(tab, card);
      return;
    }
    // a two-player task shows each side the same view of the game (slimevolley
    // mirrors observations), so one game is enough: the member's own, the one it's
    // seated first in, unless it was opened on another
    const ep = eps.episodes.find((e) => e.index === tab.game) || eps.episodes.find((e) => e.seat === 0) || eps.episodes[0];
    const at = { step: eps.step, game: ep.index };
    // a new player only when the episode changes, so one that's playing carries on
    const shown = `${eps.step}.${ep.index}`;
    if (card.shown === shown) return;
    card.shown = shown;
    card.foot.replaceChildren();
    card.player = null;
    card.episodeStep = eps.step;
    card.shows = h("div", { class: "loading", text: "loading…" });
    placeMember(tab, card);
    const render = RENDERERS[eps.env];
    let arrays;
    try {
      if (!render) throw new Error(`no renderer for ${eps.env}`);
      arrays = await data.memberEpisode(eps.step, ep);
    } catch (e) {
      if (card.shown === shown) {
        card.shows = h("div", { class: "media-error", text: `couldn't show this episode: ${e.message}` });
        placeMember(tab, card);
      }
      return;
    }
    if (dead || card.shown !== shown) return;
    // games of several players: say who played which seat, in the order and colours of
    // the picture; the others open on this same game
    const players = ep.players.map((p) => ({ ...p, birth_species: lineage.known(p.id) ? lineage.birthSpecies[p.id] : null }));
    const seatOf = (p, seat) =>
      seatPlayer(p.id === tab.id ? h("b", {}, nameEl(p.name || `#${p.id}`)) : p.name ? genomeLink(open, p.id, p.name, at) : `#${p.id}`, seat, eps.env, p.reward);
    if (players.length > 1) card.foot.replaceChildren(matchup(players.map(seatOf)));
    card.arrays = arrays;
    card.rows = obsRows(arrays, players);
    // the member's own agent, the first of them if it plays several (a flock)
    const own = card.rows.find((r) => r.id === tab.id);
    const view = render(arrays);
    card.player = listen(episodePlayer(view, { seat: own ? own.seat : ep.seat }));
    card.player.onSeat = (seat) => {
      // seats whose observations weren't kept are still someone's
      const id = card.rows.find((r) => r.seat === seat)?.id ?? players[seat]?.id;
      if (id === tab.id) {
        card.player.setSeat(seat);
        linkMember(tab);
      } else if (id != null) {
        // another member's agent: its own tab, on this same game
        open(id, at);
      }
      return id != null;
    };
    card.shows = card.player.el;
    placeMember(tab, card);
    // a race's members are named under their cars; anything else says who played
    // which seat below
    if (carNames(view, card.player, players, { open, self: tab.id, at })) card.foot.replaceChildren();
    linkMember(tab);
  }

  // The member's line of descent, each ancestor's network blended into the next, and
  // for a 2D classification, the decision boundary it drew. A line never changes, so
  // it's drawn once per tab
  async function loadDescent(tab, card) {
    if (card.shown) return;
    card.shown = true;
    const line = await data.descent(tab.id).catch(() => null);
    if (dead || !state.tabs.includes(tab)) return;
    if (!line?.networks.length) {
      card.shown = false;
      return;
    }
    // the boundary over the plane the member's episode covers
    let lim = null;
    const eps = await memberData(tab, "episodes");
    if (eps?.env === "classification_2d" && eps.episodes.length) {
      try {
        const { points } = await data.memberEpisode(eps.step, eps.episodes[0]);
        lim = 1.02 * points.data.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
      } catch {
        // drawn without it
      }
    }
    if (dead || !state.tabs.includes(tab)) return;
    card.el.hidden = false;
    const info = h("span", { class: "latest" });
    card.hdr.replaceChildren(h("span", { class: "title", text: "lineage evolution" }), h("span", { class: "spacer" }), info);
    // (a tab switched away from while this loaded has no width yet)
    const view = descentView(line, (card.body.clientWidth || 720) - 22, { lim });
    const player = episodePlayer(view, { maxHeight: view.height });
    player.el.classList.add("descent");
    // the ancestor shown, named in the header
    let named = null;
    player.onFrame = (frame) => {
      const { ancestor: a, hidden, connections } = view.at(frame);
      if (a === named) return;
      named = a;
      const who = a.id === tab.id ? h("b", {}, nameEl(a.name)) : genomeLink(open, a.id, a.name);
      info.replaceChildren(who, ` · generation ${a.born} · fitness ${fmt(a.fitness)} · ${hidden} hidden · ${connections} connections`);
    };
    player.onFrame(player.frame);
    card.body.replaceChildren(player.el);
  }

  // the line of descent from its founder, straight across the middle, and the
  // ancestors near it, laid out left to right by the generation they were born in
  function pedigreeView(ind, width) {
    const nodes = new Map(ind.pedigree.map((n) => [n.id, { ...n }]));
    const kids = new Map();
    for (const n of nodes.values()) {
      for (const p of new Set(n.parents)) {
        if (!nodes.has(p)) continue;
        if (!kids.has(p)) kids.set(p, []);
        kids.get(p).push(n);
      }
    }
    const steps = [...new Set([...nodes.values()].map((n) => n.born))].sort((a, b) => a - b);
    // LANE: from the line to the rows either side of it, room for the line's names
    const COL = 96, GAP = 24, LANE = 34, PADX = 72, PADY = 28, AXIS = 16;
    const W = Math.max(width, PADX * 2 + (steps.length - 1) * COL);
    const colX = (i) => (steps.length === 1 ? W / 2 : PADX + (i * (W - 2 * PADX)) / (steps.length - 1));

    // newest first, so each column can line up behind the offspring it already placed
    for (let i = steps.length - 1; i >= 0; i--) {
      const col = [...nodes.values()].filter((n) => n.born === steps[i]);
      for (const n of col) {
        const ys = (kids.get(n.id) || []).map((k) => k.y);
        n.bary = ys.length ? ys.reduce((a, b) => a + b, 0) / ys.length : 0;
      }
      // the line keeps its row in every column; the rest are split evenly above and
      // below it, in the order of their offspring's heights
      col.sort((a, b) => a.bary - b.bary || a.id - b.id);
      const rest = col.filter((n) => !n.on_line);
      const above = rest.slice(0, rest.length >> 1), below = rest.slice(rest.length >> 1);
      for (const n of col) if (n.on_line) n.y = 0;
      above.forEach((n, j) => (n.y = -LANE - (above.length - 1 - j) * GAP));
      below.forEach((n, j) => (n.y = LANE + j * GAP));
      for (const n of col) {
        n.x = colX(i);
        n.col = i;
      }
    }
    const ys = [...nodes.values()].map((n) => n.y);
    const lo = Math.min(...ys), hi = Math.max(...ys);
    const H = hi - lo + 2 * PADY + AXIS;
    for (const n of nodes.values()) n.y += PADY - lo;

    const svg = h("svg", { class: "ped", viewBox: `0 0 ${W} ${H}`, width: W, height: H });
    steps.forEach((st, i) => svg.append(h("text", { class: "gen", x: colX(i), y: H - 4, "text-anchor": "middle", text: st })));
    svg.append(h("text", { class: "gen axis-name", x: W - 6, y: H - 4, "text-anchor": "end", text: "generation" }));

    const edgeEls = [];
    for (const n of nodes.values()) {
      [...new Set(n.parents)].forEach((pid) => {
        const p = nodes.get(pid);
        if (!p) return;
        const fitter = pid === n.parents[0];
        const cls = fitter && p.on_line && n.on_line ? "line" : fitter ? "primary" : "mate";
        const mx = (p.x + n.x) / 2;
        // crossed with itself: its one parent's edge in green
        const self = selfCross(n) ? " self" : "";
        const el = h("path", { class: `edge ${cls}${self}`, d: `M${p.x},${p.y} C${mx},${p.y} ${mx},${n.y} ${n.x},${n.y}` });
        el.dataset.from = pid;
        el.dataset.to = n.id;
        edgeEls.push(el);
        svg.append(el);
      });
    }
    // "generation 4 · epochs 4–9"
    for (const n of nodes.values()) {
      const subject = n.id === ind.id;
      const node = h("circle", {
        class: `node${subject ? " subject" : ""}`,
        cx: n.x,
        cy: n.y,
        r: subject ? 7 : 5,
        fill: speciesColor(n.birth_species),
      });
      node.addEventListener("pointerenter", (ev) => {
        for (const el of edgeEls) el.classList.toggle("dim", el.dataset.from != n.id && el.dataset.to != n.id);
        showTip(
          ev.clientX,
          ev.clientY,
          h("div", { class: "head", text: n.name }),
          h("div", { class: "row" }, `#${n.id} · ${n.species_name} · generation ${n.born} · ${n.last > n.born ? `${w.steps} ${n.born}–${n.last}` : `${w.step} ${n.born}`}`),
          h("div", { class: "row" }, "best ", h("b", { text: fmt(n.best) }), ` · ${n.offspring} offspring`),
          selfCross(n) && h("div", { class: "row" }, "self-cross"),
        );
      });
      node.addEventListener("pointerleave", () => {
        edgeEls.forEach((el) => el.classList.remove("dim"));
        hideTip();
      });
      if (!subject) {
        node.addEventListener("click", () => {
          hideTip();
          open(n.id);
        });
      }
      svg.append(node);
      // name the line of descent, alternating above and below so neighbours don't collide
      if (n.on_line) {
        const below = (steps.length - 1 - n.col) % 2 === 0;
        svg.append(
          h("text", {
            class: `lab${subject ? " subject" : ""}`,
            x: n.x,
            y: below ? n.y + (subject ? 19 : 16) : n.y - (subject ? 12 : 10),
            "text-anchor": "middle",
            text: n.name,
          }),
        );
      }
    }
    return svg;
  }

  // ------------------------------------------------------------ the run

  let reading = null;
  const refresh = () =>
    (reading ??= data
      .refresh()
      .then((came) => {
        if (dead || !came) return;
        pollBoard();
        const tab = activeTab();
        if (tab) pollMember(tab);
        // the rest catch up when they're shown
        for (const t of state.tabs) if (t !== tab) t.stale = true;
        empty.hidden = true;
      })
      .finally(() => (reading = null)));

  // the member tabs the page had open, then the one it shows
  for (const tab of (await host.getPref(tabsKey)) || []) addTab(tab.id, tab.name);
  await data.refresh();
  if (lineage.latest) empty.hidden = true;
  else empty.firstChild.textContent = "no members logged yet";
  pollBoard();
  const member = loc.state.member != null ? Number(loc.state.member) : null;
  showTab(member, member != null ? parseAt(loc.state.at) : null);

  return {
    update(change) {
      if (change.location) {
        const next = change.location;
        const member = next.state.member != null ? Number(next.state.member) : null;
        const species = next.state.species != null ? Number(next.state.species) : null;
        const epochChanged = next.step !== state.epoch, speciesChanged = species !== state.boardSpecies;
        state.epoch = next.step;
        state.boardSpecies = species;
        // a member opened on one of its games turns its tab to it, once
        const at = next.state.at ?? null;
        if (member !== state.activeTab || (member != null && at && at !== state.at)) showTab(member, member != null ? parseAt(at) : null);
        state.at = at;
        if (epochChanged || speciesChanged) pollBoard();
      }
      if (change.run) {
        state.run = change.run;
        refresh();
      }
    },
    destroy() {
      dead = true;
      hideTip();
    },
  };
}
