// The views' lineage (neat/views/lineage.js) answers as the run monitor's server did:
// fixtures/lineage.json is a made-up history of members, with the leaderboards,
// members' records and names the server's Python lineage worked out from it.
//
//     node --test tests/views/*.test.mjs

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { Lineage } from "../../neat/views/lineage.js";
import { alias, speciesAlias } from "../../neat/views/names.js";

const fixture = JSON.parse(readFileSync(new URL("./fixtures/lineage.json", import.meta.url)));
// as JSON has it, so both sides compare alike
const plain = (x) => JSON.parse(JSON.stringify(x));

function lineage() {
  const l = new Lineage();
  for (const row of fixture.rows) l.add(row);
  return l;
}

test("names", () => {
  for (const c of fixture.aliases) {
    assert.equal(alias(c.id, c.species), c.alias);
    assert.equal(speciesAlias(c.species), c.species_alias);
  }
});

test("leaderboards", () => {
  const l = lineage();
  for (const { args, expected } of fixture.leaderboard) {
    const board = plain(l.leaderboard(args));
    // the views' rows also say which species each is in, by id
    for (const r of board.rows) delete r.species;
    assert.deepEqual(board, expected, JSON.stringify(args));
  }
});

test("members", () => {
  const l = lineage();
  for (const [gid, expected] of Object.entries(fixture.individual)) {
    assert.deepEqual(plain(l.individual(Number(gid))), expected, `member ${gid}`);
  }
  assert.equal(l.individual(10 ** 6), null);
});

test("rows can come a few at a time", () => {
  const whole = lineage();
  const parts = new Lineage();
  for (const row of fixture.rows.slice(0, 3)) parts.add(row);
  parts.leaderboard({});
  for (const row of fixture.rows.slice(3)) parts.add(row);
  assert.deepEqual(plain(parts.leaderboard({ scope: "all" })), plain(whole.leaderboard({ scope: "all" })));
});
