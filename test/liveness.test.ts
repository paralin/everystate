// Fairness written out by hand as []<>~G \/ []<><<A>>_v (issue 19). A conjunction of n such conditions must
// not be expanded into 2^n cases: like TLC, []<>p \/ []<>q is checked as []<>(p \/ q). The verdicts of
// HandFair.tla are the ones Java TLC gives.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const here = import.meta.dirname;
const bin = path.resolve(here, '../target/release/everystate');
const pick = (r: { status: string; name?: string }) => ({ status: r.status, name: r.name });
function check(spec: string, cfg: string, args: string[] = []) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'everystate-liveness-'));
  fs.copyFileSync(path.join(here, 'liveness', spec + '.tla'), path.join(dir, spec + '.tla'));
  fs.writeFileSync(path.join(dir, spec + '.cfg'), cfg);
  const r = spawnSync(bin, [...args, spec + '.tla'], { cwd: dir, encoding: 'utf8' });
  fs.rmSync(dir, { recursive: true, force: true });
  return r;
}
for (const k of [3, 17, 24, 40]) {
  test(`${k} hand-written fairness conditions`, () => {
    const r = check('ManyFair', `SPECIFICATION Spec\nCONSTANT K = ${k}\nPROPERTY Done\nCHECK_DEADLOCK FALSE\n`);
    assert.equal(r.status, 0, r.stdout);
    assert.match(r.stdout, new RegExp(`${k + 1} states generated, 2 distinct states found`));
  });
}
const VERDICTS: [string, number, number][] = [['P1', 0, 0], ['P2', 0, 0], ['P3', 13, 3], ['P4', 13, 2], ['P5', 0, 0], ['P6', 13, 3], ['P7', 0, 0]];
for (const [prop, status, states] of VERDICTS) {
  test(`HandFair ${prop}`, () => {
    const r = check('HandFair', `SPECIFICATION Spec\nCONSTANT K = 2\nPROPERTY ${prop}\nCHECK_DEADLOCK FALSE\n`);
    assert.equal(r.status, status, r.stdout);
    assert.match(r.stdout, /15 states generated, 6 distinct states found/);
    // the counterexample has as many states as TLC's
    assert.equal((r.stdout.match(/^State \d+: </gm) ?? []).length, states);
  });
}

// With several temporal properties, the result names the one the counterexample violates, as it
// does with one: each branch of the normal form comes from the negation of one property.
for (const [props, name] of [['P1 P3', 'P3'], ['P3 P1', 'P3'], ['P1 P4 P2', 'P4']]) {
  test(`HandFair PROPERTY ${props} names ${name}`, () => {
    const r = check('HandFair', `SPECIFICATION Spec\nCONSTANT K = 2\nPROPERTY ${props}\nCHECK_DEADLOCK FALSE\n`, ['-json']);
    assert.equal(r.status, 13, r.stdout);
    assert.deepEqual(pick(JSON.parse(r.stdout.trim())), { status: 'liveness', name });
  });
}
// A property that splits into parts, by a conjunction or a quantifier, is reported under its own
// name, as TLC reports it, not under the name or location of the part.
for (const [props, name] of [['P8', 'P8'], ['P1 P8', 'P8'], ['P9', 'P9'], ['P9 P1', 'P9']]) {
  test(`HandFair PROPERTY ${props} names ${name}, not a part of it`, () => {
    const r = check('HandFair', `SPECIFICATION Spec\nCONSTANT K = 2\nPROPERTY ${props}\nCHECK_DEADLOCK FALSE\n`, ['-json']);
    assert.equal(r.status, 13, r.stdout);
    assert.deepEqual(pick(JSON.parse(r.stdout.trim())), { status: 'liveness', name });
  });
}
for (const props of ['StartsAtZero NeverThree', 'NeverThree StartsAtZero']) {
  test(`a counterexample found during the search names its property: ${props}`, () => {
    const r = check('SafetyShaped', `SPECIFICATION Unbounded\nPROPERTY ${props}\n`, ['-json']);
    assert.equal(r.status, 12, r.stdout);
    assert.deepEqual(pick(JSON.parse(r.stdout.trim())), { status: 'liveness', name: 'NeverThree' });
  });
}
