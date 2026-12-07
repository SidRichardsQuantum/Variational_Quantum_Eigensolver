import { el, metricList } from "./ui.mjs";

// Exact two-electron, Ms=0 spectrum printed in notebook cell 1 (Ha).
const recordedLevels = [-1.137270, -0.532479, -0.169901, 0.479836];
const $ = (id) => document.getElementById(id);
const energy = (row) => Number(row.energy_Ha).toFixed(6);
const percent = (weight) => (100 * Number(weight)).toFixed(1) + "%";

function svgNode(tag, attributes, text) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  if (text !== undefined) node.textContent = text;
  return node;
}

function drawSpectrum(levels, overlaps, markers, assignedLevel) {
  const spectrum = $("spectrum");
  spectrum.replaceChildren();
  const descriptions = [];
  const energies = markers.map((marker) => marker.energy);
  const min = Math.min(levels[0], ...energies);
  const max = Math.max(levels.at(-1), ...energies);
  const position = (value) => 200 - 175 * (value - min) / (max - min);
  levels.forEach((level, index) => {
    const y = position(level);
    const found = index === assignedLevel;
    const overlap = overlaps[index];
    descriptions.push(`E${index}, ${level.toFixed(6)} hartree, overlap ${overlap}`);
    const group = svgNode("g", found ? { class: "found" } : {});
    group.append(
      svgNode("text", { x: 12, y: y + 4 }, "E" + index + (index === 1 ? " · target" : "")),
      svgNode("line", { x1: 95, x2: 272, y1: y, y2: y }),
      svgNode("text", { x: 289, y: y + 4 }, level.toFixed(6) + " Ha"),
      svgNode("text", { x: 485, y: y + 4, "text-anchor": "end" }, overlap),
    );
    spectrum.append(group);
  });
  for (const { energy, name, x = 155, label, selected } of markers) {
    const y = position(energy);
    const marker = svgNode("circle", { cx: x, cy: y, r: 6 });
    if (label) {
      spectrum.append(svgNode("text", { x, y: 13, "text-anchor": "middle" }, label));
      if (!selected) marker.setAttribute("opacity", "0.45");
    }
    marker.setAttribute("class", "energy-marker");
    marker.append(svgNode("title", {}, name + " · " + energy.toFixed(6) + " Ha"));
    spectrum.append(marker);
    descriptions.push(name + " energy " + energy.toFixed(6) + " hartree");
  }
  spectrum.setAttribute("aria-label", descriptions.join(". "));
}

function comparisonTable(metrics, runs) {
  for (const [label, format] of metrics) {
    const tr = el("tr");
    const heading = el("th", label);
    heading.scope = "row";
    tr.append(heading, ...runs.map((run) => el("td", format(run))));
    $("comparison").append(tr);
  }
}

async function loadReplay() {
  const response = await fetch("/api/replays/h2-excitation");
  if (!response.ok) throw new Error("Benchmark table unavailable");
  const rows = await response.json();
  const runs = ["QSE", "QSE + exchanges"].map((method) =>
    [0, 1].map((index) => rows.find((row) =>
      row.method === method && Number(row.solver_index) === index)),
  );
  const metrics = [
    ["Ground energy (Ha)", ([ground]) => energy(ground)],
    ["State 1 energy (Ha)", ([, state]) => energy(state)],
    ["Exact sector level found", ([, state]) => "E" + state.sector_level],
    ["Overlap with E1", ([, state]) => percent(state.sector_E1_weight)],
    ["Weight in sector", ([, state]) => percent(state.sector_weight)],
  ];
  comparisonTable(metrics, runs);
  function update() {
    const expanded = $("exchanges").checked;
    const state = runs[Number(expanded)][1];
    const assigned = Number(state.sector_level);
    const residual = Math.max(0, state.sector_weight - state.assigned_weight);
    const overlaps = recordedLevels.map((_, level) => {
      if (level === assigned) return percent(state.assigned_weight);
      if (level === 1) return percent(state.sector_E1_weight);
      return residual < 0.001 ? "<0.1%" : "unreported";
    });
    drawSpectrum(recordedLevels, overlaps, [{ energy: Number(state.energy_Ha), name: "QSE state 1" }], assigned);
    const detail = expanded
      ? "Adding X₀X₂ and X₁X₃ expands the retained subspace from two dimensions to four."
      : "The original pool spans two dimensions and skips the first excitation.";
    $("assignment").textContent = "State 1 lands on E" + state.sector_level +
      " with " + percent(state.sector_E1_weight) + " overlap with E1. " + detail;
  }
  $("exchanges").addEventListener("change", update);
  update();
  $("replay-status").hidden = true;
  $("replay-results").hidden = false;
}

async function loadLive(source, digest) {
  document.title = "H₂ excitation analysis · VQE Experiment Studio";
  document.querySelector(".eyebrow").textContent = "H₂ / SAVED VQE PREPARATION";
  document.querySelector(".footnote").hidden = true;
  $("replay-status").textContent = "Projecting your saved state into four QSE subspaces…";
  const sourceLink = el("a", "View source VQE run", "replay-link");
  sourceLink.href = "/?run=" + encodeURIComponent(source);
  $("replay-status").before(sourceLink);
  const response = await fetch("/api/runs/" + encodeURIComponent(source) +
    "/h2-excitation?" + new URLSearchParams({ digest }));
  const data = await response.json();
  if (!response.ok) throw new Error(data.error);
  const { levels, runs } = data;
  const summary = el("p", `Saved VQE preparation · ${data.steps ?? "unknown"} updates · seed ${data.seed} · ${data.mapping}.`);
  const details = metricList([
    ["Reference sector", `N = ${data.sector.electrons}, Mₛ = ${data.sector.twice_ms / 2}`],
    ["Sector ground energy (E0)", `${levels[0].toFixed(8)} Ha`],
    ["Prepared-state energy", `${data.source_energy.toFixed(8)} Ha`],
    ["Absolute error from sector E0", `${data.ground_error_mHa.toPrecision(4)} mHa`],
    ["Particle number ⟨N⟩", data.source_diagnostics.particle_number.toFixed(6)],
    ["Spin projection ⟨Sz⟩", data.source_diagnostics.spin_projection.toFixed(6)],
    ["Total spin ⟨S²⟩", data.source_diagnostics.spin_squared.toFixed(6)],
    ["Prepared-state weight in sector", percent(data.source_sector_weight)],
  ]);
  details.id = "source-diagnostics";
  sourceLink.before(summary, details);
  $("recorded-controls").hidden = true;
  $("live-controls").hidden = false;
  const names = { original: "Original", alpha: "X₀X₂", beta: "X₁X₃", both: "Both" };
  const header = document.querySelector(".replay-table thead tr");
  header.replaceChildren(...["QSE result", ...runs.map((run) => names[run.pool])].map((label) => {
    const th = el("th", label);
    th.scope = "col";
    return th;
  }));
  $("chart-help").textContent = "Lines mark exact sector energies in hartree. Each dot shows a pool’s second QSE energy. The highlighted dot and overlap percentages follow your selection.";
  $("comparison-title").textContent = "Compare the operator pools";
  comparisonTable([
    ["Retained rank", (run) => run.rank],
    ["QSE ground energy (Ha)", (run) => run.energies[0].toFixed(6)],
    ["State 1 energy (Ha)", (run) => run.energies[1]?.toFixed(6) ?? "—"],
    ["Overlap with E1", (run) => run.weights ? percent(run.weights[1]) : "—"],
    ["Weight in sector", (run) => run.weights ? percent(run.weights.reduce((a, b) => a + b, 0)) : "—"],
  ], runs);
  function update() {
    const alpha = $("alpha").checked;
    const beta = $("beta").checked;
    const key = alpha ? (beta ? "both" : "alpha") : (beta ? "beta" : "original");
    const run = runs.find((pool) => pool.pool === key);
    const markers = runs.flatMap((pool, index) => pool.energies.length < 2 ? [] : [{
      energy: pool.energies[1], x: 110 + index * 48, selected: pool === run,
      label: names[pool.pool], name: names[pool.pool],
    }]);
    drawSpectrum(levels, levels.map((_, i) => run.weights ? percent(run.weights[i]) : "—"), markers);
    $("assignment").textContent = run.weights
      ? `${names[key]} · State 1 has ${percent(run.weights[1])} overlap with E1. Retained rank: ${run.rank}.`
      : "This pool retained only one dimension, so it returned only a ground state.";
  }
  $("live-controls").addEventListener("change", update);
  update();
  $("replay-status").hidden = true;
  $("replay-results").hidden = false;
}

const query = new URLSearchParams(location.search);
const source = query.get("source");
(source ? loadLive(source, query.get("digest") ?? "") : loadReplay()).catch((error) => {
  $("replay-status").textContent = source
    ? "Could not analyze this preparation. " + error.message
    : "Could not load the H₂ benchmark. Check that the published table is present in this checkout and reload.";
});
