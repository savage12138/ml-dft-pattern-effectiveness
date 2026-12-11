import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { buildTrace, comparePair, traceCsv } from "./dist/model.js";

const site = new URL("./dist/data/", import.meta.url);
const repo = new URL("../../", import.meta.url);
const json = url => JSON.parse(readFileSync(url, "utf8"));
const manifest = json(new URL("manifest.json", site));
const rare = readFileSync(new URL("rare.bin", site));

function readPool(seed) {
  return {
    pool: json(new URL(seed + ".json", site)),
    detections: readFileSync(new URL(seed + ".bin", site)),
  };
}

test("all 200 coverage checkpoints match the frozen study", () => {
  const protocol = json(new URL("configs/c1908_final_v1.json", repo));
  const published = json(new URL("results/c1908_final_summary.json", repo));
  const threshold = protocol.reference.primary_observations[1];
  assert.deepEqual(manifest.seeds, protocol.candidate_generator.seeds);
  assert.deepEqual(manifest.budgets, protocol.metrics.budgets);
  assert.deepEqual(Object.keys(manifest.methods).sort(), [...protocol.methods].sort());

  for (const seed of manifest.seeds) {
    const { pool, detections } = readPool(seed);
    const results = published.pools[seed].thresholds[threshold].methods;
    for (const method of protocol.methods) {
      const rows = buildTrace(pool, detections, rare, method, protocol.candidate_generator.patterns_per_pool);
      for (const budget of manifest.budgets) {
        const expected = results[method].budgets[budget];
        const row = rows[budget - 1];
        assert.deepEqual([row.cumulativeTotal, row.cumulativeRare], [expected.total, expected.rare],
          `Pool ${seed}, ${method}, rank ${budget}`);
      }
    }
  }
});

const exampleSeed = 19081001;
const exampleMethod = "rare_logistic";
const { pool, detections } = readPool(exampleSeed);

test("patterns 859 and 190 share 449 faults and differ at 15 inputs", () => {
  const [[a], [b]] = pool.orders[exampleMethod];
  assert.deepEqual([a, b], [859, 190]);
  assert.deepEqual(comparePair(detections, manifest.bytesPerPattern, a, b),
    { onlyA: 622, shared: 449, onlyB: 566, union: 1637 });
  const [bitsA] = pool.patterns[a], [bitsB] = pool.patterns[b];
  assert.equal(bitsA.length, 33);
  assert.equal(bitsB.length, 33);
  assert.equal([...bitsA].filter((bit, i) => bit !== bitsB[i]).length, 15);
});

test("the 50-pattern CSV preserves Gradio's headers, input width, scores and contributions", () => {
  const rows = buildTrace(pool, detections, rare, exampleMethod, 50);
  const lines = traceCsv(rows, exampleSeed, exampleMethod).trimEnd().split("\n");
  assert.equal(lines.length, 51);
  assert.equal(lines[0], "rank,pattern_id,inputs,score,detected,new_total,new_rare,cumulative_total,cumulative_rare,circuit,pool_seed,method");
  // Retain the score at full exported precision, including differences in the final digit across platforms.
  const order = pool.orders[exampleMethod];
  assert.equal(lines[1], `1,859,000000000010111000000110101001010,${order[0][1]},1071,1071,19,1071,19,c1908,19081001,rare_logistic`);
  assert.equal(lines[50], `50,227,000110001100000001011110100010011,${order[49][1]},756,0,0,3182,358,c1908,19081001,rare_logistic`);
});
