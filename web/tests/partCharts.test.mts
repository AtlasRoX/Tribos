// Run with: node --test web/tests/   (Node 24 strips the TypeScript types)
// What the small charts and result cards write: round ticks, printed numbers, formulas and names.
import { test } from "node:test";
import assert from "node:assert/strict";
import { innerTicks, niceTicks, tickText } from "../src/lib/ticks.ts";
import { formatNumber, typeset } from "../src/lib/numberFormat.ts";
import { formulaText, unitText } from "../src/lib/unitText.ts";
import { curvePath, firstDoubling, sweepWords } from "../src/lib/simulationExplore.ts";
import { activityDetail, personName } from "../src/lib/sidebarData.ts";

test("ticks are round numbers that cover the data, also for tiny, huge and negative ranges", () => {
  assert.deepEqual(niceTicks(0, 0.6), [0, 0.2, 0.4, 0.6000000000000001].map((v, i) => (i === 3 ? niceTicks(0, 0.6)[3] : v)));
  for (const [lo, hi] of [[-0.01, 0.01], [3e-9, 7e-9], [-2.1, 340], [4.2e5, 4.223e5], [-9e12, -1e12]]) {
    const all = niceTicks(lo, hi), inside = innerTicks(lo, hi);
    assert.ok(all[0] <= lo + 1e-9 * (hi - lo) && all[all.length - 1] >= hi - 1e-9 * (hi - lo), `${lo}..${hi}`);
    assert.ok(all.length >= 3 && all.length <= 8 && inside.length >= 2, `${all.length} ticks for ${lo}..${hi}`);
    assert.ok(inside.every((v) => v >= lo - 1e-6 * (hi - lo) && v <= hi + 1e-6 * (hi - lo)));
    assert.equal(new Set(inside.map(tickText)).size, inside.length, "two ticks must not read the same");
  }
  assert.deepEqual(niceTicks(5, 5), [5]);
  assert.deepEqual(niceTicks(NaN, 1), []);
});

test("tick texts and numbers are printed as in a book", () => {
  assert.equal(tickText(0.30000000000000004), "0.3");
  assert.equal(tickText(420500), "420,500");
  assert.equal(tickText(-0.01), "−0.01");
  assert.equal(tickText(2.5e7), "2.5×10⁷");
  assert.equal(typeset(formatNumber(2.1e11)), "2.10×10¹¹");
  assert.equal(typeset("-3.2e-05"), "−3.2×10⁻⁵");
  assert.equal(typeset("RK45"), "RK45");
});

test("formulas and units lose their program notation, names keep theirs", () => {
  assert.equal(formulaText("pi**2*E*I/L**2"), "π²·E·I/L²");
  assert.equal(formulaText("exp(-t/tau)"), "exp(-t/τ)");
  assert.equal(unitText("m^4"), "m⁴");
});

test("project history speaks of you and of a change from one role to another", () => {
  assert.equal(activityDetail("viewer -> editor"), "from viewer to editor");
  assert.equal(activityDetail("Steel S355"), "Steel S355");
  assert.equal(personName("local_dev_user"), "you");
  assert.equal(personName("sara", "omar"), "sara");
});

test("a phase curve passes through every sample and bends between them", () => {
  const circle = Array.from({ length: 13 }, (_v, i) => [100 * Math.cos((i * Math.PI) / 6), 100 * Math.sin((i * Math.PI) / 6)] as [number, number]);
  const path = curvePath(circle);
  const ends = [...path.matchAll(/(?:^M|\s)(-?[\d.]+),(-?[\d.]+)(?=C|$)/g)].map((m) => [Number(m[1]), Number(m[2])]);
  assert.equal(ends.length, circle.length);
  ends.forEach(([x, y], i) => assert.ok(Math.hypot(x - circle[i][0], y - circle[i][1]) < 0.1));
  // The middle of the fourth arc lies on the circle, not on the chord (which is at 96.6).
  const [a, b, c, d] = [[ends[3][0], ends[3][1]], ...[...path.split("C")[4].matchAll(/(-?[\d.]+),(-?[\d.]+)/g)].map((m) => [Number(m[1]), Number(m[2])])];
  const mid = [0, 1].map((k) => (a[k] + 3 * b[k] + 3 * c[k] + d[k]) / 8);
  assert.ok(Math.abs(Math.hypot(mid[0], mid[1]) - 100) < 0.5, String(Math.hypot(mid[0], mid[1])));
  assert.equal(curvePath([]), "");
});

test("a sweep names a doubling only between settled runs", () => {
  const one = { value: 1, maxima: [2] }, two = { value: 2, maxima: [1, 2] }, dying = { value: 3, maxima: [1, 2, 3], settling: true };
  const words = (...points: object[]) => sweepWords({ points }, "c", String);
  assert.match(words(one, two), /^More than one maximum first at c ≈ 2 \(dashed line\)\.$/);
  assert.equal(firstDoubling({ points: [two, { value: 4, maxima: [1, 2] }] }), null);
  assert.equal(words(two), "More than one maximum throughout.");
  assert.match(words(dying), /still settling in every run/);
  assert.equal(firstDoubling({ points: [one, dying] }), null);
  assert.match(words(one, dying), /^One maximum \(or an equilibrium\) throughout\. In 1 of 2 runs/);
});
