const byId = id => document.getElementById(id);
const fixed = value => value.toFixed(6);
const percent = value => (100 * value).toFixed(1) + "%";
const strength = value => value == null ? "—" : value.toPrecision(3);
const spin = s => s < 1e-6 ? "singlet" : Math.abs(s - 2) < 1e-6 ? "triplet" : "mixed spin";
let data, comparison;
let selected = "LR-VQE";

function plot({levels, rows}) {
  const gaps = byId("axis").value === "gap";
  const exact = levels.map(l => l.energy_Ha - (gaps ? levels[0].energy_Ha : 0));
  const starts = rows.map(r => gaps ? 0 : r.ground_Ha);
  const ends = rows.map(r => gaps ? r.gap_Ha : r.excited_Ha);
  const min = Math.min(...exact, ...starts, ...ends);
  const max = Math.max(...exact, ...starts, ...ends);
  const x = value => 112 + 650 * (value - min) / (max - min);
  const guides = exact.map((value, i) => {
    // Stagger labels so the nearby LiH singlet and triplet remain distinct.
    const y = i % 2 ? 40 : 20;
    return `<line x1="${x(value)}" x2="${x(value)}" y1="${y+6}" y2="270"
      stroke="${i === 1 ? '#7bd9c4' : '#556675'}" stroke-dasharray="4 4"/>
      <text x="${x(value)}" y="${y}" text-anchor="middle" class="${i===1?'target':''}">E${i} · ${fixed(value)}</text>`;
  });
  const lanes = rows.map((r, i) => {
    const y = 68 + 38 * i;
    const color = r.assignment === "E1" ? "#7bd9c4" : "#ffca89";
    return `<g><title>${r.method} · ${fixed(starts[i])} → ${fixed(ends[i])} Ha</title>
      <text x="14" y="${y+4}" class="${r.method===selected?'target':''}">${r.method}</text>
      <line x1="${x(starts[i])}" x2="${x(ends[i])}" y1="${y}" y2="${y}" stroke="${color}" stroke-width="2"/>
      <circle cx="${x(starts[i])}" cy="${y}" r="4" fill="#101720" stroke="${color}"/>
      <circle cx="${x(ends[i])}" cy="${y}" r="5" fill="${color}"/>
      <text x="880" y="${y+4}" text-anchor="end">${fixed(ends[i])}</text></g>`;
  });
  byId("chart").innerHTML = guides.join("") + lanes.join("");
}

function inspect(method) {
  selected = method;
  const row = comparison.rows.find(r => r.method === method);
  for (const button of byId("methods").querySelectorAll("button")) {
    button.setAttribute("aria-pressed", button.textContent === method);
  }
  plot(comparison);
  const mismatch = Math.abs(row.excited_Ha - row.expectation_Ha);
  const reason = mismatch > 1e-8
    ? `Reported energy differs from the vector expectation by ${(1000*mismatch).toPrecision(4)} mHa.`
    : row.sector_weight < 0.9 ? "Less than 90% lies in the selected sector."
    : row.assignment === "mixed" ? "No exact level reaches 90% overlap."
    : `${percent(Math.max(...row.overlaps))} of the vector lies in ${row.assignment}.`;
  byId("detail").innerHTML = `<h3>${method} · ${row.assignment}</h3>
    <p>${reason} The ${row.state_kind.replaceAll("_"," ")} vector has ${spin(row.spin_squared)} character and ${percent(row.sector_weight)} sector weight.</p>
    <p class="muted">Reported transition ${fixed(row.ground_Ha)} → ${fixed(row.excited_Ha)} Ha · Vector expectation ${fixed(row.expectation_Ha)} Ha · Variance ${row.variance_Ha2.toExponential(2)} Ha²</p>`;
}

function render() {
  const system = data[byId("molecule").value];
  const rows = system.rows.filter(r => r.seed === +byId("seed").value && r.steps === +byId("steps").value);
  comparison = {...system, rows};
  const levels = system.levels;
  byId("status").textContent = `${system.bond_length_A} Å · STO-3G · 2 active electrons in 2 orbitals · Mₛ = 0 · Jordan–Wigner · UCCSD / Adam`;
  byId("target").textContent = `Exact E0 → E1 gap · ${fixed(levels[1].energy_Ha-levels[0].energy_Ha)} Ha`;
  byId("levels").innerHTML = levels.map((l,i) =>
    `<span>E${i} · ${spin(l.spin_squared)}${i ? ' · f = '+strength(l.oscillator_strength) : ''}</span>`).join("");
  byId("methods").innerHTML = rows.map(r => `<tr>
    <td><button>${r.method}</button></td><td>${fixed(r.gap_Ha)}</td><td>${r.gap_error_mHa.toPrecision(4)}</td>
    <td class="${r.assignment==='E1'?'':'warning'}">${r.assignment}</td>
    ${r.overlaps.map(p => `<td class="${p>=0.9?'high':p>=0.4?'mid':'low'}" title="${p}">${percent(p)}</td>`).join("")}
    <td>${r.spin_squared.toFixed(4)}</td><td>${strength(r.oscillator_strength)}</td></tr>`).join("");
  inspect(selected);
}

try {
  const response = await fetch("/api/replays/spectrum");
  if (!response.ok) throw new Error("Spectrum unavailable");
  data = await response.json();
  render();
  byId("results").hidden = false;
  document.querySelectorAll("select").forEach(el => el.addEventListener("change", render));
  byId("methods").addEventListener("click", event => {
    if (event.target.matches("button")) inspect(event.target.textContent);
  });
  byId("export").addEventListener("click", () => {
    const link = document.createElement("a");
    link.download = `${comparison.molecule}-spectrum-${byId("steps").value}-seed${byId("seed").value}.json`;
    link.href = URL.createObjectURL(new Blob([JSON.stringify(comparison,null,2)], {type:"application/json"}));
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  });
} catch {
  byId("status").textContent = "Could not load the recorded spectrum. Regenerate it with python -m studio.spectrum.";
}
