import { buildTrace, comparePair, traceCsv } from "./model.js";

const byId = id => document.getElementById(id);
const format = value => value.toLocaleString("en-US");
const number = new Intl.NumberFormat("en-US", { maximumFractionDigits: 4 });
const controls = {
  pool: byId("pool"), method: byId("method"), budget: byId("budget"),
  a: byId("pair-a"), b: byId("pair-b"),
};
const chart = byId("coverage-chart");
const rankRows = byId("rank-rows");
const inspector = byId("inspector");
const comparePrevious = byId("compare-previous");
const download = byId("download-csv");
const cache = new Map();
let manifest, rare, pool, detections, rows = [];
let rank = 1, measure = "all", ready = false, request = 0;
let chartWidth = 0, chartScale;

function options(select, entries) {
  select.replaceChildren(...entries.map(([value, label]) => new Option(label, value)));
}

async function fetchData(filename, binary = false) {
  const response = await fetch(new URL("./data/" + filename, import.meta.url));
  if (!response.ok) throw new Error("Could not load " + filename);
  return binary ? new Uint8Array(await response.arrayBuffer()) : response.json();
}

function loadPool(seed) {
  if (!cache.has(seed)) {
    const promise = Promise.all([fetchData(seed + ".json"), fetchData(seed + ".bin", true)])
      .then(([data, bits]) => {
        if (bits.length !== data.patterns.length * manifest.bytesPerPattern) {
          throw new Error("The pool's fault data is incomplete.");
        }
        return [data, bits];
      })
      .catch(error => {
        cache.delete(seed);
        throw error;
      });
    cache.set(seed, promise);
  }
  return cache.get(seed);
}

function clearResults() {
  ready = false;
  rows = [];
  [chart, rankRows, inspector, byId("comparison"), byId("chart-readout")].forEach(el => el.replaceChildren());
  ["budget-count", "total-count", "rare-count"].forEach(id => { byId(id).textContent = "—"; });
  [controls.a, controls.b].forEach(el => el.replaceChildren());
  [controls.a, controls.b, comparePrevious, download].forEach(el => { el.disabled = true; });
}

function showError(error) {
  clearResults();
  byId("run-status").textContent = "Could not open the results. Reload the page to try again.";
  console.error(error);
}

function renderRanking() {
  // A button gives every rank the same keyboard behavior as an ordinary link or control.
  rankRows.innerHTML = rows.map(r => `<tr data-rank="${r.rank}">
    <td><button type="button" class="rank-button" aria-label="Inspect rank ${r.rank}, pattern ${r.id}">${format(r.rank)}</button></td>
    <td>${r.id}</td><td>+${format(r.newTotal)}</td><td>${format(r.cumulativeTotal)}</td></tr>`).join("");
}

function signalRow(label, high, total, explanation) {
  return `<div class="signal-row"><div class="signal-title"><strong>${label}</strong><span>${format(high)} of ${format(total)} high</span></div>
    <div class="signal-meter" aria-hidden="true"><i style="width:${100 * high / total}%"></i></div>
    <p class="detail-note">${explanation}</p></div>`;
}

function renderInspector() {
  const r = rows[rank - 1];
  const [bits, gateHigh, outputHigh] = pool.patterns[r.id];
  const inputsHigh = bits.split("1").length - 1;
  const wasOpen = inspector.querySelector("details")?.open;
  const scoreLabel = controls.method.value === "rare_logistic" ? "rare-hit score" : "predicted fault fraction";
  const score = r.score == null ? "" : ` The ${scoreLabel} is ${number.format(r.score)}.`;
  const pins = manifest.pins.map((pin, i) => `<li class="${bits[i] === "1" ? "is-high" : ""}"
    aria-label="Pin ${pin}, logic ${bits[i]}"><b>${bits[i]}</b><small>${pin}</small></li>`).join("");
  inspector.dataset.rank = rank;
  inspector.dataset.patternId = r.id;
  inspector.innerHTML = `<div class="inspector-heading"><h3>Pattern ${r.id}</h3><span class="rank-chip">Rank ${format(rank)} of ${format(rows.length)}</span></div>
    <h4 class="subheading">Fault contribution</h4>
    <dl class="metric-grid">
      <div><dt>Detected here</dt><dd>${format(r.detected)}</dd></div>
      <div><dt>New at this rank</dt><dd>${format(r.newTotal)}</dd></div>
      <div><dt>New rare faults</dt><dd>${format(r.newRare)}</dd></div></dl>
    <p class="detail-note">Earlier ranks already detected ${format(r.detected - r.newTotal)} of this pattern’s faults. Through rank ${format(rank)}, the set covers ${format(r.cumulativeTotal)} distinct faults, including ${format(r.cumulativeRare)} rare.</p>
    <h4 class="subheading">Fault-free signals</h4><div class="signal-list">
      ${signalRow("Input bits", inputsHigh, manifest.pins.length, "The input pins this pattern drives to logic 1.")}
      ${signalRow("Gate outputs", gateHigh, manifest.gateCount, "Internal gates that produce a 1 when these inputs are applied.")}
      ${signalRow("Primary outputs", outputHigh, manifest.outputCount, "Circuit output pins where a 1 can be observed.")}
    </div>
    <details class="pin-details"${wasOpen ? " open" : ""}><summary>Input vector · ${manifest.pins.length} pins</summary>
      <p class="detail-note">Each bit appears above its input pin in circuit order.${score}</p>
      <ol class="pin-grid" aria-label="Applied input bits">${pins}</ol></details>`;
  comparePrevious.disabled = rank === 1;
}

function renderComparison() {
  if (!ready) return;
  const target = byId("comparison");
  if (rows.length < 2 || controls.a.value === controls.b.value) {
    target.innerHTML = rows.length < 2
      ? '<p class="detail-note">Choose a budget of at least two patterns to compare their detections.</p>'
      : '<p class="detail-note">Select two different patterns to compare their detections.</p>';
    return;
  }
  const a = Number(controls.a.value), b = Number(controls.b.value);
  const { onlyA, shared, onlyB, union } = comparePair(detections, manifest.bytesPerPattern, a, b);
  const bitsA = pool.patterns[a][0], bitsB = pool.patterns[b][0];
  const different = manifest.pins.filter((_, i) => bitsA[i] !== bitsB[i]).length;
  const wasOpen = target.querySelector("details")?.open;
  const pins = manifest.pins.map((pin, i) => {
    const differs = bitsA[i] !== bitsB[i];
    return `<li class="${differs ? "is-different" : ""}" aria-label="Pin ${pin}, pattern ${a} drives ${bitsA[i]}, pattern ${b} drives ${bitsB[i]}">
      <b>${bitsA[i]} ${bitsB[i]}</b><small>${pin}</small></li>`;
  }).join("");
  const segment = (key, value) => `<i class="segment-${key}" style="width:${100 * value / Math.max(union, 1)}%"></i>`;
  target.innerHTML = `<div class="overlap-bar" aria-hidden="true">${segment("a", onlyA)}${segment("shared", shared)}${segment("b", onlyB)}</div>
    <dl class="pair-metrics metric-grid">
      <div><dt>Only ${a}</dt><dd>${format(onlyA)}</dd></div>
      <div><dt>Shared faults</dt><dd>${format(shared)}</dd></div>
      <div><dt>Only ${b}</dt><dd>${format(onlyB)}</dd></div></dl>
    <p class="pair-summary">Together, these patterns detect <strong>${format(union)} distinct faults</strong>.</p>
    <details class="pin-details"${wasOpen ? " open" : ""}><summary>Compare inputs · ${different} of ${manifest.pins.length} pins differ</summary>
      <p class="detail-note">Values show pattern ${a} on the left and pattern ${b} on the right. Differing pairs are underlined.</p>
      <ol class="pin-grid" aria-label="Compared input bits">${pins}</ol></details>`;
}

function setPairOptions() {
  const entries = rows.map(r => [r.id, `Pattern ${r.id} · rank ${format(r.rank)}`]);
  options(controls.a, entries);
  options(controls.b, entries);
  controls.a.selectedIndex = 0;
  controls.b.selectedIndex = Math.min(1, rows.length - 1);
  controls.a.disabled = controls.b.disabled = rows.length < 2;
  renderComparison();
}

function showReadout(n) {
  const row = rows[n - 1];
  const value = measure === "all" ? row.cumulativeTotal : row.cumulativeRare;
  const fresh = measure === "all" ? row.newTotal : row.newRare;
  const label = measure === "all" ? "faults" : "rare faults";
  const message = `Rank ${format(n)} · Pattern ${row.id} · ${format(value)} ${label} through this rank (+${format(fresh)} new)`;
  const readout = byId("chart-readout");
  if (readout.textContent !== message) readout.textContent = message;
}

function updateChartMarker() {
  const svg = chart.firstElementChild;
  if (!svg || !chartScale) return;
  const r = rows[rank - 1];
  const { x, y, bottom, field } = chartScale;
  const cx = x(rank), cy = y(r[field]);
  const line = svg.querySelector(".chart-selected-line");
  line.setAttribute("d", `M${cx} ${bottom}V${cy}`);
  const marker = svg.querySelector(".chart-selected");
  marker.setAttribute("cx", cx);
  marker.setAttribute("cy", cy);
  svg.setAttribute("aria-valuenow", rank);
  svg.setAttribute("aria-valuetext", `Rank ${format(rank)}, pattern ${r.id}, ${format(r[field])} ${measure === "rare" ? "rare " : ""}faults`);
  showReadout(rank);
}

function selectRank(next) {
  if (!ready || !Number.isInteger(next) || next < 1 || next > rows.length) return;
  rankRows.querySelector('[aria-current="true"]')?.removeAttribute("aria-current");
  rank = next;
  const row = rankRows.children[rank - 1];
  row.setAttribute("aria-current", "true");
  // Keep the active row visible inside the ranking without moving the surrounding page.
  const viewport = rankRows.closest(".table-scroll");
  if (viewport) {
    const frame = viewport.getBoundingClientRect();
    const header = rankRows.parentElement.tHead.getBoundingClientRect().height;
    const rect = row.getBoundingClientRect();
    if (rect.top < frame.top + header) viewport.scrollTop += rect.top - frame.top - header;
    else if (rect.bottom > frame.bottom) viewport.scrollTop += rect.bottom - frame.bottom;
  }
  renderInspector();
  updateChartMarker();
}

function tickStep(maximum) {
  const rough = Math.max(1, maximum / 4);
  const scale = 10 ** Math.floor(Math.log10(rough));
  return [1, 2, 2.5, 5, 10].find(step => step * scale >= rough) * scale;
}

function renderChart() {
  if (!ready) return;
  const width = Math.max(240, Math.round(chart.getBoundingClientRect().width));
  chartWidth = width;
  const height = width < 440 ? 210 : 245;
  const left = 48, top = 14, right = width - 14, bottom = height - 36;
  const budget = rows.length;
  const all = measure === "all";
  const field = all ? "cumulativeTotal" : "cumulativeRare";
  const reference = controls.method.value === "random" ? [] :
    pool.randomCheckpoints.filter(([at]) => at <= budget);
  const referenceIndex = all ? 1 : 2;
  const maximum = Math.max(rows.at(-1)[field], ...reference.map(row => row[referenceIndex]), 1);
  const step = Math.ceil(tickStep(maximum));
  const ymax = Math.ceil(maximum / step) * step;
  const x = n => left + (right - left) * n / budget;
  const y = n => bottom - (bottom - top) * n / ymax;
  chartScale = { x, y, bottom, field, left, right, width };
  const ys = [];
  for (let tick = 0; tick <= ymax; tick += step) {
    ys.push(`<path class="chart-grid" stroke="#d8e1de" d="M${left} ${y(tick)}H${right}"/>
      <text class="chart-axis-label" x="${left - 8}" y="${y(tick)}" dy=".34em" text-anchor="end">${format(tick)}</text>`);
  }
  const ticks = width < 440 ? 4 : 5;
  const xs = [...new Set(Array.from({length: ticks + 1}, (_, i) => Math.round(budget * i / ticks)))];
  const xticks = xs.map(n => `<text class="chart-axis-label" x="${x(n)}" y="${bottom + 16}" text-anchor="middle">${format(n)}</text>`).join("");
  const lineColor = "#126650";
  const line = `M${left} ${bottom}` + rows.map(r => `H${x(r.rank).toFixed(2)}V${y(r[field]).toFixed(2)}`).join("");
  const dots = budget <= 100 ? rows.map(r => `<circle class="chart-point" data-rank="${r.rank}" cx="${x(r.rank)}" cy="${y(r[field])}" r="${budget <= 50 ? 2.6 : 1.7}" fill="${lineColor}"/>`).join("") : "";
  const references = reference.map(row => `<path class="chart-baseline" fill="white" stroke="#aa6035" stroke-width="1.8" d="M${x(row[0])} ${y(row[referenceIndex]) - 3.5}l3.5 3.5 -3.5 3.5 -3.5 -3.5Z"><title>Recorded random checkpoint, rank ${row[0]}, ${format(row[referenceIndex])} ${all ? "faults" : "rare faults"}</title></path>`).join("");
  chart.innerHTML = `<svg class="coverage-plot" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" width="100%" height="${height}"
    role="slider" tabindex="0" aria-label="Coverage by rank. Use the arrow keys to inspect a pattern." aria-valuemin="1" aria-valuemax="${budget}"
    style="display:block;font:11px system-ui,sans-serif;fill:#586765;cursor:crosshair">
    ${ys.join("")}${xticks}<text class="chart-axis-label" x="${(left + right) / 2}" y="${height - 2}" text-anchor="middle">Pattern rank</text>
    <path class="chart-area" fill="${lineColor}" opacity=".09" d="${line}V${bottom}Z"/>
    <path class="chart-line" fill="none" stroke="${lineColor}" stroke-width="2.6" stroke-linejoin="round" d="${line}"/>
    ${dots}${references}
    <path class="chart-selected-line" fill="none" stroke="${lineColor}" stroke-width="1" stroke-dasharray="3 4"/>
    <circle class="chart-selected" pointer-events="none" r="4.6" fill="${lineColor}" stroke="white" stroke-width="2"/>
    </svg>`;
  byId("all-faults").setAttribute("aria-pressed", all);
  byId("rare-faults").setAttribute("aria-pressed", !all);
  const key = byId("baseline-key");
  if (key) key.hidden = !reference.length;
  updateChartMarker();
}

function reveal(el) {
  const box = el.getBoundingClientRect();
  if (box.top < 0 || box.top > window.innerHeight - 100) {
    el.scrollIntoView({ block: "start", behavior: "instant" });
  }
}

function rankAtPointer(event) {
  const svg = chart.firstElementChild;
  const box = svg.getBoundingClientRect();
  const { left, right, width } = chartScale;
  const x = (event.clientX - box.left) * width / box.width;
  return Math.max(1, Math.min(rows.length, Math.round((x - left) / (right - left) * rows.length)));
}

chart.addEventListener("click", event => {
  if (!ready) return;
  const point = event.target.closest("[data-rank]");
  selectRank(point ? Number(point.dataset.rank) : rankAtPointer(event));
  reveal(inspector);
});
chart.addEventListener("pointermove", event => {
  if (ready && event.pointerType !== "touch") showReadout(rankAtPointer(event));
});
chart.addEventListener("pointerleave", () => { if (ready) showReadout(rank); });
chart.addEventListener("keydown", event => {
  if (!ready) return;
  const move = { ArrowLeft: rank - 1, ArrowDown: rank - 1, ArrowRight: rank + 1,
    ArrowUp: rank + 1, Home: 1, End: rows.length, PageUp: rank + 10, PageDown: rank - 10 };
  if (event.key in move) {
    event.preventDefault();
    selectRank(Math.max(1, Math.min(rows.length, move[event.key])));
  } else if (event.key === "Enter") {
    inspector.tabIndex = -1;
    inspector.focus({ preventScroll: true });
    reveal(inspector);
  }
});
for (const [id, metric] of [["all-faults", "all"], ["rare-faults", "rare"]]) {
  byId(id).addEventListener("click", () => { measure = metric; renderChart(); });
}
rankRows.addEventListener("click", event => {
  const row = event.target.closest("tr[data-rank]");
  if (ready && row) {
    selectRank(Number(row.dataset.rank));
    reveal(inspector);
  }
});
comparePrevious.addEventListener("click", () => {
  if (!ready || rank < 2) return;
  controls.a.value = rows[rank - 2].id;
  controls.b.value = rows[rank - 1].id;
  renderComparison();
  controls.a.focus({ preventScroll: true });
  reveal(controls.a);
});
controls.a.addEventListener("change", renderComparison);
controls.b.addEventListener("change", renderComparison);
download.addEventListener("click", () => {
  if (!ready) return;
  const seed = controls.pool.value, method = controls.method.value;
  const url = URL.createObjectURL(new Blob([traceCsv(rows, seed, method)], { type: "text/csv;charset=utf-8" }));
  const link = document.createElement("a");
  link.download = `c1908-${seed}-${method}-${rows.length}.csv`;
  link.href = url;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
new ResizeObserver(([entry]) => {
  if (ready && Math.round(entry.contentRect.width) !== chartWidth) renderChart();
}).observe(chart);

async function showRun() {
  const current = ++request;
  const seed = controls.pool.value, method = controls.method.value, budget = Number(controls.budget.value);
  if (!cache.has(seed)) clearResults();
  ready = false;
  [controls.a, controls.b, comparePrevious, download].forEach(el => { el.disabled = true; });
  byId("run-status").textContent = "Loading verified results…";
  try {
    const data = await loadPool(seed);
    if (current !== request) return;
    [pool, detections] = data;
    rows = buildTrace(pool, detections, rare, method, budget);
    rank = 1;
    const last = rows.at(-1);
    byId("total-count").textContent = format(last.cumulativeTotal);
    byId("rare-count").textContent = format(last.cumulativeRare);
    byId("budget-count").textContent = format(budget);
    ready = true;
    download.disabled = false;
    renderRanking();
    renderChart();
    selectRank(rank);
    setPairOptions();
    byId("run-status").textContent = `Showing ${format(budget)} ranked ${budget === 1 ? "pattern" : "patterns"} from pool ${seed}.`;
  } catch (error) {
    if (current === request) showError(error);
  }
}

async function start() {
  try {
    [manifest, rare] = await Promise.all([fetchData("manifest.json"), fetchData("rare.bin", true)]);
    if (rare.length !== manifest.bytesPerPattern) throw new Error("The rare fault data is incomplete.");
    options(controls.pool, manifest.seeds.map(seed => [seed, String(seed)]));
    options(controls.method, Object.entries(manifest.methods));
    options(controls.budget, manifest.budgets.map(budget => [budget, format(budget)]));
    controls.pool.value = "19081001";
    controls.method.value = "rare_logistic";
    controls.budget.value = "50";
    for (const select of [controls.pool, controls.method, controls.budget]) {
      select.disabled = false;
      select.addEventListener("change", showRun);
    }
    await showRun();
  } catch (error) {
    showError(error);
  }
}

start();
