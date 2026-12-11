// A bit has the same fault identity in every pattern and in the independent rare mask.
const ones = Uint8Array.from({ length: 256 }, (_, byte) => byte.toString(2).replaceAll("0", "").length);

export function buildTrace(pool, detections, rare, method, budget) {
  const seen = new Uint8Array(rare.length);
  let cumulativeTotal = 0;
  let cumulativeRare = 0;
  return pool.orders[method].slice(0, budget).map(([id, score], index) => {
    let detected = 0;
    let newTotal = 0;
    let newRare = 0;
    const offset = id * rare.length;
    for (let i = 0; i < rare.length; i++) {
      const bits = detections[offset + i];
      const fresh = bits & ~seen[i];
      detected += ones[bits];
      newTotal += ones[fresh];
      newRare += ones[fresh & rare[i]];
      seen[i] |= bits;
    }
    cumulativeTotal += newTotal;
    cumulativeRare += newRare;
    return {
      rank: index + 1, id, inputs: pool.patterns[id][0], score, detected,
      newTotal, newRare, cumulativeTotal, cumulativeRare,
    };
  });
}

export function comparePair(detections, bytesPerPattern, a, b) {
  let onlyA = 0;
  let shared = 0;
  let onlyB = 0;
  for (let i = 0; i < bytesPerPattern; i++) {
    const bitsA = detections[a * bytesPerPattern + i];
    const bitsB = detections[b * bytesPerPattern + i];
    onlyA += ones[bitsA & ~bitsB];
    shared += ones[bitsA & bitsB];
    onlyB += ones[bitsB & ~bitsA];
  }
  return { onlyA, shared, onlyB, union: onlyA + shared + onlyB };
}

export function traceCsv(rows, seed, method) {
  const lines = [
    "rank,pattern_id,inputs,score,detected,new_total,new_rare,cumulative_total,cumulative_rare,circuit,pool_seed,method",
  ];
  // These protocol fields are numeric, binary strings, or fixed alphanumeric identifiers.
  for (const r of rows) {
    lines.push([r.rank, r.id, r.inputs, r.score, r.detected, r.newTotal, r.newRare,
      r.cumulativeTotal, r.cumulativeRare, "c1908", seed, method].join(","));
  }
  return lines.join("\n") + "\n";
}
