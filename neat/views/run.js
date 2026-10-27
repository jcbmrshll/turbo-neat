// What the views read of a run, all through host (SPEC.md §7.3), as neat/monitor.py
// logs it: media entries by key and step, the members stream (a Lineage, see
// lineage.js), and the files of each generation: everyone's networks, returns and the
// episodes they played. What a server once worked out on demand (a member's network,
// its returns, its line of descent) is worked out here from those.
//
//   const run = new RunData(host, meta, { lineage: true });
//   await run.refresh();                   // again after the run logs more
//   run.entries("episode")                 // its entries, by step
//   await run.network(id, step)            // a member's network, or null
//   await run.descent(id)                  // its line of descent, or null

import { ndArrays, slice } from "./episodes.js";
import { Lineage } from "./lineage.js";
import { alias } from "./names.js";

// the most ancestors a line of descent shows
const LINE_NETWORKS = 150;
// generations' files read at once, and generations' networks kept decoded
const READS = 6;
const NETWORKS_KEPT = 16;

// fn over items, at most `limit` at a time, in order
async function mapLimit(items, limit, fn) {
  const out = new Array(items.length);
  let next = 0;
  const worker = async () => {
    while (next < items.length) {
      const i = next++;
      out[i] = await fn(items[i], i);
    }
  };
  await Promise.all(Array.from({ length: Math.min(limit, items.length) }, worker));
  return out;
}

// a generation's networks (neat/monitor.py Networks), with where each genome's
// connections and nodes start
function indexNetworks(a) {
  const ids = a.ids.data, nc = a.num_connections.data, nn = a.num_nodes.data;
  const row = new Map();
  const connStart = new Int32Array(ids.length), nodeStart = new Int32Array(ids.length);
  let c = 0, n = 0;
  for (let i = 0; i < ids.length; i++) {
    row.set(ids[i], i);
    connStart[i] = c;
    nodeStart[i] = n;
    c += nc[i];
    n += nn[i];
  }
  return { a, row, connStart, nodeStart };
}

// one genome's arrays out of a generation's packed networks, or null
function unpackNetwork(packed, gid) {
  const i = packed.row.get(gid);
  if (i == null) return null;
  const { a, connStart, nodeStart } = packed;
  const c0 = connStart[i], c1 = c0 + a.num_connections.data[i];
  const n0 = nodeStart[i], n1 = n0 + a.num_nodes.data[i];
  return {
    from_nodes: a.from_nodes.data.subarray(c0, c1),
    to_nodes: a.to_nodes.data.subarray(c0, c1),
    weights: a.weights.data.subarray(c0, c1),
    activation_ids: a.activation_ids.data.subarray(n0, n1),
    biases: a.biases.data.subarray(n0, n1),
  };
}

// the genome config's names: activation functions by id, by name (or for runs from
// before inputs and outputs had their own, activation_fns), and the inputs' and
// outputs' labels
function networkConfig(genomeConfig) {
  const g = genomeConfig ?? {};
  return {
    inputSize: g.input_size,
    outputSize: g.output_size,
    activations: g.activations || g.activation_fns || [],
    inputLabels: g.input_labels ?? null,
    outputLabels: g.output_labels ?? null,
  };
}

// A condensed graph (connections in topological order) as the network views draw it,
// {type: "network", nodes, edges}. Nodes are indexed by id: inputs, then outputs,
// then hidden nodes.
export function describeNetwork(arrays, config) {
  const { inputSize, outputSize, activations } = config;
  const numIO = inputSize + outputSize;
  const inputLabels = config.inputLabels || [...Array(inputSize).keys()].map(String);
  const outputLabels = config.outputLabels || [...Array(outputSize).keys()].map(String);
  const from = Array.from(arrays.from_nodes), to = Array.from(arrays.to_nodes);
  const ids = [...new Set([...Array(numIO).keys(), ...from, ...to])].sort((a, b) => a - b);
  const nodes = ids.map((i) => {
    const [kind, label] = i < inputSize ? ["input", inputLabels[i]] : i < numIO ? ["output", outputLabels[i - inputSize]] : ["hidden", null];
    return { id: i, kind, label, activation: activations[arrays.activation_ids[i]] ?? "?", bias: arrays.biases[i] };
  });
  const edges = from.map((f, k) => ({ from: f, to: to[k], weight: arrays.weights[k] }));
  return { type: "network", nodes, edges };
}

// At most `most` of items, in order: the preferred ones, then evenly spaced others; or
// if there are too many preferred, evenly spaced ones of them, the first and last
// always among them.
export function pick(items, preferred, most) {
  const spaced = (xs, n) => {
    const out = new Set();
    if (n <= 0 || !xs.length) return out;
    // numpy's linspace, truncated
    for (let j = 0; j < n; j++) out.add(xs[Math.floor(n === 1 ? 0 : (j * (xs.length - 1)) / (n - 1))]);
    return out;
  };
  const sorted = (s) => [...s].sort((a, b) => a - b);
  if (preferred.size > most) return sorted(spaced(sorted(preferred), most));
  const rest = items.filter((i) => !preferred.has(i));
  return sorted(new Set([...preferred, ...spaced(rest, Math.min(most - preferred.size, rest.length))]));
}

// to 5 decimal places, as lines of descent are kept
const round5 = (x) => Math.round(x * 1e5) / 1e5;

export class RunData {
  // with lineage, it reads the members stream too, and the members' episodes
  constructor(host, meta, { lineage = false } = {}) {
    this.host = host;
    this.meta = meta;
    this.config = networkConfig(meta.config?.genome_config);
    this.lineage = lineage ? new Lineage() : null;
    // key -> [entries], in the order logged
    this.byKey = new Map();
    this.entriesNext = 0;
    this.membersNext = 0;
    // step -> {env, players} of the members' episodes
    this.episodeIndex = new Map();
    this.episodesNext = 0;
    // decoded networks by file, the most recently used last
    this.networks = new Map();
    this.descents = new Map();
  }

  // read what the run logged since the last time; whether anything came
  async refresh() {
    const host = this.host;
    const reads = [host.entries({ since: this.entriesNext })];
    if (this.lineage) {
      reads.push(host.stream("members", { since: this.membersNext }), host.stream("member_episodes", { since: this.episodesNext }));
    }
    const [entries, members, episodes] = await Promise.all(reads);
    this.entriesNext = entries.next;
    for (const e of entries.rows) {
      if (!this.byKey.has(e.key)) this.byKey.set(e.key, []);
      this.byKey.get(e.key).push(e);
    }
    let came = entries.rows.length > 0;
    if (members) {
      this.membersNext = members.next;
      for (const row of members.rows) this.lineage.add(row);
      this.episodesNext = episodes.next;
      for (const row of episodes.rows) this.episodeIndex.set(row.step, row);
      came ||= members.rows.length > 0 || episodes.rows.length > 0;
    }
    return came;
  }

  // a key's entries, by step
  entries(key) {
    return this.byKey.get(key) ?? [];
  }

  // a key's entry at a step (the first, if several), or null
  entryAt(key, step) {
    return this.entries(key).find((e) => e.step === step) ?? null;
  }

  // a member's name, from the species it was born into; null if it isn't known
  nameOf(gid) {
    const l = this.lineage;
    return l?.known(gid) ? alias(gid, l.birthSpecies[gid]) : null;
  }

  // ------------------------------------------------------------ networks

  async networksAt(step) {
    const entry = this.entryAt("networks", step);
    if (!entry) return null;
    let packed = this.networks.get(entry.file);
    if (packed) this.networks.delete(entry.file);
    else packed = indexNetworks(ndArrays(await this.host.arrays(entry.file)));
    this.networks.set(entry.file, packed);
    if (this.networks.size > NETWORKS_KEPT) this.networks.delete(this.networks.keys().next().value);
    return packed;
  }

  // the epochs of a member's life whose networks were logged
  networkSteps(gid) {
    const l = this.lineage;
    const steps = this.entries("networks").map((e) => e.step);
    if (!l?.known(gid)) return steps;
    return steps.filter((s) => s >= l.born[gid] && s <= l.last[gid]);
  }

  // a genome's network in the epoch `step`, {type, nodes, edges, step}; null if it
  // wasn't logged
  async network(gid, step) {
    const packed = await this.networksAt(step);
    const arrays = packed && unpackNetwork(packed, gid);
    if (!arrays) return null;
    return { ...describeNetwork(arrays, this.config), step };
  }

  // ------------------------------------------------------------ returns

  // A summary of the member's reward in every episode it played, over every epoch it
  // was alive, or null if the run didn't log them.
  async returns(gid) {
    const l = this.lineage;
    if (!l?.known(gid)) return null;
    const entries = this.entries("returns").filter((e) => e.step >= l.born[gid] && e.step <= l.last[gid]);
    const rows = await mapLimit(entries, READS, async (e) => {
      const a = ndArrays(await this.host.arrays(e.file));
      const i = a.ids.data.indexOf(gid);
      return i < 0 ? null : a.returns.at(i).data;
    });
    const found = rows.filter(Boolean);
    const r = found.flatMap((row) => Array.from(row)).filter(Number.isFinite);
    if (!r.length) return null;
    r.sort((a, b) => a - b);
    const mean = r.reduce((a, b) => a + b, 0) / r.length;
    const mid = r.length >> 1;
    return {
      episodes: r.length,
      epochs: found.length,
      mean,
      median: r.length % 2 ? r[mid] : (r[mid - 1] + r[mid]) / 2,
      max: r.at(-1),
      min: r[0],
      stddev: Math.sqrt(r.reduce((a, b) => a + (b - mean) ** 2, 0) / r.length),
    };
  }

  // ------------------------------------------------------------ episodes

  // a test's episode, {name: NdArray}
  async episode(entry) {
    return ndArrays(await this.host.arrays(entry.file));
  }

  // the epochs of a member's life whose members' episodes were logged
  episodeSteps(gid) {
    const l = this.lineage;
    return [...this.episodeIndex.keys()].filter((s) => l.known(gid) && s >= l.born[gid] && s <= l.last[gid]).sort((a, b) => a - b);
  }

  // The episodes a member played in one of its epochs (its latest by default), and
  // who played them with it: {step, env, episodes: [{index, seat, players}]}; null
  // if none were logged.
  memberEpisodes(gid, step = null) {
    const steps = this.episodeSteps(gid);
    if (!steps.length) return null;
    step ??= steps.at(-1);
    const index = this.episodeIndex.get(step);
    if (!index) return null;
    const episodes = [];
    index.players.forEach((players, i) => {
      const seat = players.indexOf(gid);
      if (seat < 0) return;
      episodes.push({ index: i, seat, players: players.map((p) => ({ id: p, name: this.nameOf(p) })) });
    });
    return { step, env: index.env, episodes };
  }

  // one of an epoch's members' episodes, {name: NdArray}, with each player's reward
  // over the episode in ep.players if it recorded rewards
  async memberEpisode(step, ep) {
    const chunk = this.entries("member_episodes").find(
      (e) => e.step === step && e.attrs && ep.index >= e.attrs.start && ep.index < e.attrs.start + e.attrs.count,
    );
    if (!chunk) throw new Error(`no file has episode ${ep.index} of epoch ${step}`);
    const arrays = slice(ndArrays(await this.host.arrays(chunk.file)), ep.index - chunk.attrs.start);
    const rewards = arrays.rewards;
    if (rewards && rewards.shape.length === 2) {
      const final = rewards.at(rewards.shape[0] - 1);
      ep.players.forEach((p, seat) => (p.reward = final.data[seat]));
    }
    return arrays;
  }

  // ------------------------------------------------------------ descent

  // A member's line of descent (lineage.js lineOfDescent) with each ancestor's network
  // as it was born: every ancestor whose structure changed, then evenly spaced
  // others, at most LINE_NETWORKS of them. null if no network along it was logged.
  async descent(gid) {
    if (this.descents.has(gid)) return this.descents.get(gid);
    const l = this.lineage;
    if (!l?.known(gid)) return null;
    const line = l.lineOfDescent(gid);
    const born = line.map((a) => l.born[a]);
    const logged = new Set(this.entries("networks").map((e) => e.step));
    // which ancestors have a network logged, and its size: a change of size is a
    // change of structure. The members stream says each one's size, so only the
    // networks shown are read
    const has = line.map((_, i) => i).filter((i) => logged.has(born[i]));
    const size = (i) => `${l.birthConnections[line[i]]},${l.birthNodes[line[i]]}`;
    const changed = has.filter((i, j) => j === 0 || l.birthConnections[line[i]] < 0 || size(i) !== size(has[j - 1]));
    const shown = pick(has, new Set([...changed, ...has.slice(-1)]), LINE_NETWORKS);

    const { inputSize, outputSize } = this.config;
    const numIO = inputSize + outputSize;
    const networks = (
      await mapLimit(shown, READS, async (i) => {
        const packed = await this.networksAt(born[i]);
        const arrays = packed && unpackNetwork(packed, line[i]);
        if (!arrays) return null;
        const edges = Array.from(arrays.from_nodes, (f, k) => [f, arrays.to_nodes[k], round5(arrays.weights[k])]);
        const used = [...new Set([...Array(numIO).keys(), ...edges.flatMap((e) => [e[0], e[1]])])].sort((a, b) => a - b);
        // [id, activation, bias] of the nodes drawn: the inputs and outputs, and
        // hidden nodes on an edge
        return { index: i, edges, nodes: used.map((n) => [n, arrays.activation_ids[n], round5(arrays.biases[n])]) };
      })
    ).filter(Boolean);
    if (!networks.length) return null;
    const result = {
      id: gid,
      line: line.map((a, i) => ({ id: a, name: alias(a, l.birthSpecies[a]), born: born[i], fitness: l.fitnessAtBirth(a) })),
      networks,
      input_size: inputSize,
      output_size: outputSize,
      input_labels: this.config.inputLabels,
      output_labels: this.config.outputLabels,
      activations: this.config.activations,
    };
    // a line never changes, once the member's own network is in
    if (networks.at(-1).index === line.length - 1) this.descents.set(gid, result);
    return result;
  }
}

