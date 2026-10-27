// The family history of a run's population, for the leaderboard and lineage views,
// worked out in the browser from the run's "members" stream (neat/monitor.py): a
// row per generation,
//
//     {"step": 12, "ids": [...], "parents": [[a, b], ...], "species": [...],
//      "fitness": [...], "connections": [...], "nodes": [...]}
//
// connections and nodes, each member's network size, are there when the run logged
// its networks too.
//
// A Lineage takes rows as they come (add) and keeps, for every genome id ever seen,
// when it was born and last seen, its parents, species and fitness, in arrays indexed
// by id. Genome ids are handed out densely, in birth order, so a genome's parents
// always have smaller ids than it does.

import { alias, speciesAlias } from "./names.js";

// how many parents off the line of descent the pedigree reaches: each step brings at
// most twice as many ancestors per member of the line
export const PEDIGREE_REACH = 3;

// a JSON-safe number: null for NaN and infinities
const num = (x) => (Number.isFinite(x) ? x : null);

// a typed array of `size`, holding `old`'s values and `fill` past them
function grown(old, size, fill) {
  const out = new old.constructor(size);
  out.fill(fill);
  out.set(old);
  return out;
}

export class Lineage {
  constructor() {
    this.generations = [];
    this.genIndex = new Map(); // step -> index into generations
    this.maxSpecies = -1;
    this.size = 0;
    // per genome id; -1 (or NaN for fitness) for ids not seen yet
    this.born = new Int32Array(0);
    this.last = new Int32Array(0);
    this.parents = new Int32Array(0); // two per id, the fitter first
    this.birthSpecies = new Int32Array(0);
    this.species = new Int32Array(0);
    this.fitness = new Float64Array(0);
    this.best = new Float64Array(0);
    this.offspring = new Int32Array(0);
    // its network's size in the generation it was born into, or -1 if not logged
    this.birthConnections = new Int32Array(0);
    this.birthNodes = new Int32Array(0);
  }

  // ------------------------------------------------------------ indexing

  grow(size) {
    const old = this.born.length;
    if (size <= old) return;
    const n = Math.max(size, 2 * old);
    this.born = grown(this.born, n, -1);
    this.last = grown(this.last, n, -1);
    this.parents = grown(this.parents, 2 * n, -1);
    this.birthSpecies = grown(this.birthSpecies, n, -1);
    this.species = grown(this.species, n, -1);
    this.fitness = grown(this.fitness, n, NaN);
    this.best = grown(this.best, n, NaN);
    this.offspring = grown(this.offspring, n, 0);
    this.birthConnections = grown(this.birthConnections, n, -1);
    this.birthNodes = grown(this.birthNodes, n, -1);
  }

  // index a generation's row of the members stream
  add(row) {
    const step = row.step;
    const n = row.ids.length;
    if (!n) return;
    const ids = Int32Array.from(row.ids);
    const species = Int32Array.from(row.species);
    const fitness = Float64Array.from(row.fitness, (f) => (f == null ? NaN : f));
    let top = 0;
    for (let i = 0; i < n; i++) top = Math.max(top, ids[i], row.parents[i][0], row.parents[i][1]);
    this.grow(top + 1);
    this.size = Math.max(this.size, top + 1);

    const newborn = [];
    for (let i = 0; i < n; i++) {
      const g = ids[i];
      if (this.born[g] < 0) {
        newborn.push(g);
        const [p, m] = row.parents[i];
        this.born[g] = step;
        this.parents[2 * g] = p;
        this.parents[2 * g + 1] = m;
        this.birthSpecies[g] = species[i];
        if (row.connections) this.birthConnections[g] = row.connections[i];
        if (row.nodes) this.birthNodes[g] = row.nodes[i];
        // a mate that is also the fitter parent is one parent, not two
        if (p >= 0) this.offspring[p]++;
        if (m >= 0 && m !== p) this.offspring[m]++;
      }
      this.last[g] = step;
      this.species[g] = species[i];
      this.fitness[g] = fitness[i];
      // fmax: NaN only if both are
      const b = this.best[g];
      if (Number.isNaN(b) || fitness[i] > b) this.best[g] = Number.isNaN(fitness[i]) ? b : fitness[i];
      if (species[i] > this.maxSpecies) this.maxSpecies = species[i];
    }

    // 1 + how many did better; NaN ranks last
    const worse = Array.from(fitness, (f) => (Number.isNaN(f) ? Infinity : -f));
    const sorted = [...worse].sort((a, b) => a - b);
    const rank = Int32Array.from(worse, (v) => lowerBound(sorted, v) + 1);

    this.genIndex.set(step, this.generations.length);
    this.generations.push({ step, ids, species, fitness, rank, newborn: Int32Array.from(newborn) });
  }

  // ------------------------------------------------------------ queries

  get latest() {
    return this.generations.at(-1) ?? null;
  }

  known(gid) {
    return gid >= 0 && gid < this.born.length && this.born[gid] >= 0;
  }

  parentsOf(gid) {
    return [this.parents[2 * gid], this.parents[2 * gid + 1]];
  }

  // who a genome is: its name (after the species it was born into) and record
  summary(gid) {
    const latest = this.latest;
    return {
      id: gid,
      name: alias(gid, this.birthSpecies[gid]),
      species: this.species[gid],
      species_name: speciesAlias(this.species[gid]),
      birth_species: this.birthSpecies[gid],
      born: this.born[gid],
      last: this.last[gid],
      alive: latest != null && this.last[gid] === latest.step,
      age: this.last[gid] - this.born[gid] + 1,
      fitness: num(this.fitness[gid]),
      best: num(this.best[gid]),
      offspring: this.offspring[gid],
      parents: this.parentsOf(gid),
    };
  }

  // [step, fitness, rank] for every generation the genome was in
  history(gid) {
    const lo = this.genIndex.get(this.born[gid]), hi = this.genIndex.get(this.last[gid]);
    const points = [];
    for (const gen of this.generations.slice(lo, hi + 1)) {
      const i = gen.ids.indexOf(gid);
      if (i >= 0) points.push([gen.step, num(gen.fitness[i]), gen.rank[i]]);
    }
    return points;
  }

  speciesNames() {
    const names = {};
    for (let s = 0; s <= this.maxSpecies; s++) names[s] = speciesAlias(s);
    return names;
  }

  // the generation logged at epoch `step`, or the last one before it (the latest if
  // null)
  generationAt(step) {
    const gens = this.generations;
    if (step == null || !gens.length) return gens.at(-1);
    let i = 0;
    while (i + 1 < gens.length && gens[i + 1].step <= step) i++;
    return gens[i];
  }

  // every genome's fitness, species and last epoch as of generation `gen`, as last
  // seen up to then, and how many offspring it had by then
  asOf(gen) {
    if (gen === this.latest) return { fitness: this.fitness, species: this.species, last: this.last, offspring: this.offspring };
    const n = this.born.length;
    const fitness = new Float64Array(n).fill(NaN);
    const species = new Int32Array(n).fill(-1);
    const last = new Int32Array(n).fill(-1);
    for (const g of this.generations.slice(0, this.genIndex.get(gen.step) + 1)) {
      for (let i = 0; i < g.ids.length; i++) {
        fitness[g.ids[i]] = g.fitness[i];
        species[g.ids[i]] = g.species[i];
        last[g.ids[i]] = g.step;
      }
    }
    const offspring = new Int32Array(n);
    for (let g = 0; g < n; g++) {
      if (this.born[g] < 0 || this.born[g] > gen.step) continue;
      const [p, m] = this.parentsOf(g);
      if (p >= 0) offspring[p]++;
      if (m >= 0 && m !== p) offspring[m]++;
    }
    return { fitness, species, last, offspring };
  }

  // The `limit` fittest genomes among a generation ("alive") or everyone the run had
  // seen by then ("all"), of one species if given; and the species there are to
  // choose from, biggest first. The generation is the latest, or the one logged at
  // epoch `step` (or the last before it), with everyone's record as it stood then.
  leaderboard({ scope = "alive", limit = 50, species = null, step = null } = {}) {
    const latest = this.latest;
    if (!latest) return { step: null, rows: [], species: [], species_names: {} };
    const gen = this.generationAt(step);
    let ids;
    if (scope === "alive") ids = [...new Set(gen.ids)];
    else if (scope === "all") {
      ids = [];
      for (let g = 0; g < this.born.length; g++) if (this.born[g] >= 0 && this.born[g] <= gen.step) ids.push(g);
    } else throw new Error("scope must be alive or all");
    const at = this.asOf(gen);
    // a genome's species is the one it was in when last seen
    const counts = new Map();
    for (const g of ids) counts.set(at.species[g], (counts.get(at.species[g]) ?? 0) + 1);
    if (species != null) ids = ids.filter((g) => at.species[g] === species);
    // fittest first, ties to the oldest id
    const key = (g) => (Number.isNaN(at.fitness[g]) ? -Infinity : at.fitness[g]);
    ids.sort((a, b) => key(b) - key(a) || a - b);
    const row = (gid) => {
      const born = this.born[gid], seen = at.last[gid];
      return {
        id: gid,
        name: alias(gid, this.birthSpecies[gid]),
        species: at.species[gid],
        species_name: speciesAlias(at.species[gid]),
        birth_species: this.birthSpecies[gid],
        born,
        last: seen,
        alive: seen === gen.step,
        age: seen - born + 1,
        fitness: num(at.fitness[gid]),
        offspring: at.offspring[gid],
      };
    };
    let total = 0;
    for (let g = 0; g < this.born.length; g++) if (this.born[g] >= 0 && this.born[g] <= gen.step) total++;
    return {
      step: gen.step,
      latest: latest.step,
      population: gen.ids.length,
      total,
      rows: ids.slice(0, limit).map(row),
      species: [...counts]
        .sort((a, b) => b[1] - a[1] || a[0] - b[0])
        .map(([s, members]) => ({ id: s, name: speciesAlias(s), members })),
      species_names: this.speciesNames(),
    };
  }

  // how many of the current generation descend from the genome (not counting itself)
  livingDescendants(gid) {
    const latest = this.latest;
    const desc = new Uint8Array(this.born.length);
    desc[gid] = 1;
    // parents are born before their offspring, so one pass forward in time reaches
    // every descendant
    for (const gen of this.generations.slice(this.genIndex.get(this.born[gid]) + 1)) {
      for (const c of gen.newborn) {
        const [p, m] = this.parentsOf(c);
        desc[c] = (p >= 0 && desc[p]) || (m >= 0 && desc[m]) ? 1 : 0;
      }
    }
    desc[gid] = 0;
    let count = 0;
    for (const g of latest.ids) count += desc[g];
    return count;
  }

  // the genome's line of descent, founder first: each member's fitter parent, whose
  // structure it inherits. Ids only go down, so this always ends at a founder.
  lineOfDescent(gid) {
    const line = [gid];
    while (this.parents[2 * line.at(-1)] >= 0) line.push(this.parents[2 * line.at(-1)]);
    return line.reverse();
  }

  // the genome's fitness in the generation it was born into
  fitnessAtBirth(gid) {
    const gen = this.generations[this.genIndex.get(this.born[gid])];
    const i = gen.ids.indexOf(gid);
    return i >= 0 ? num(gen.fitness[i]) : null;
  }

  // Everything the lineage view shows about one genome: its record, its own fitness
  // history, its offspring, and its pedigree: its line of descent back to a founder,
  // and the ancestors up to PEDIGREE_REACH parents off it. null if it isn't known.
  individual(gid) {
    if (!this.known(gid)) return null;
    const latest = this.latest;
    const line = this.lineOfDescent(gid);

    // the pedigree: the whole line, then each step through either parent takes an
    // ancestor one further off it. Counting fitter parents too keeps it to
    // 2 + 4 + ... + 2^reach ancestors per member of the line, not every mate's own
    // line back to a founder
    const reachOf = new Map(line.map((a) => [a, 0]));
    let frontier = line;
    for (let r = 1; r <= PEDIGREE_REACH; r++) {
      const next = [];
      for (const x of frontier) {
        for (const p of this.parentsOf(x)) {
          if (p >= 0 && !reachOf.has(p)) {
            reachOf.set(p, r);
            next.push(p);
          }
        }
      }
      frontier = next;
    }
    const pedigree = [...reachOf].map(([a, r]) => ({ ...this.summary(a), reach: r, on_line: r === 0 }));

    const offspring = [];
    for (let c = gid + 1; c < this.born.length; c++) {
      if (this.parents[2 * c] === gid || this.parents[2 * c + 1] === gid) offspring.push(this.summary(c));
    }
    offspring.sort((a, b) => (b.best ?? -Infinity) - (a.best ?? -Infinity));

    return {
      ...this.summary(gid),
      step: latest.step,
      population: latest.ids.length,
      history: this.history(gid),
      descendants: this.livingDescendants(gid),
      pedigree,
      offspring_list: offspring.slice(0, 60),
      species_names: this.speciesNames(),
    };
  }
}

// the first index of a sorted array whose value is >= v
function lowerBound(sorted, v) {
  let lo = 0, hi = sorted.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (sorted[mid] < v) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}
