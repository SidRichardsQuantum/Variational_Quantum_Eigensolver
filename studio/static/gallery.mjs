import { el } from "./ui.mjs";
import { svgNode as svg, energyChart } from "./charts.mjs";
import {
  convergenceView,
  player,
  growthView,
  dynamicsView,
} from "./playback.mjs";

function optimizerView(data) {
  const scene = el("section");
  scene.append(
    el("h2", "H₂ · VQE convergence"),
    el(
      "p",
      "Adam and gradient descent begin with the same UCCSD angles at 0.74 Å. Watch the energy gap to the exact ground state after each update. Step sizes are 0.15 and 0.35 respectively.",
      "muted",
    ),
    convergenceView(
      [
        { label: "Adam", energies: data.vqe.Adam },
        { label: "Gradient descent", energies: data.vqe.GradientDescent },
      ],
      "Iteration",
      data.reference,
    ),
  );
  return scene;
}

function imaginaryView(data) {
  const scene = el("section"),
    updates = [];
  const chart = energyChart(
    [
      { label: "VarQITE", energies: data.energies, times: data.times },
      { label: "Exact", energies: data.exact_energies, times: data.times },
    ],
    "Imaginary time (a.u.)",
    "Energy (Ha)",
    updates,
  );
  const bands = el("div", undefined, "weights");
  for (const [name, weights] of [
    ["VarQITE", data.ground],
    ["Exact", data.exact_ground],
  ]) {
    const row = el("div"),
      meter = el("progress"),
      label = el("span");
    meter.setAttribute("aria-label", name + " ground weight");
    row.append(el("strong", name), meter, label);
    bands.append(row);
    updates.push((i) => {
      meter.value = weights[i];
      label.textContent = (100 * weights[i]).toFixed(3) + "%";
    });
  }
  const controls = player(
    data.times.length,
    (i) => {
      updates.forEach((update) => update(i));
      return (
        "τ = " +
        data.times[i].toFixed(2) +
        " a.u. · VarQITE " +
        data.energies[i].toFixed(7) +
        " Ha · Exact " +
        data.exact_energies[i].toFixed(7) +
        " Ha"
      );
    },
    240,
  );
  scene.append(
    el("h2", "H₂ · Imaginary-time evolution"),
    el(
      "p",
      "Starting from the VQE example’s initial state, compare projected UCCSD evolution with normalised exact imaginary-time evolution. Teal shows ground-state probability and gold shows all excited states combined.",
      "muted",
    ),
    controls,
    el("h3", "Ground-state probability"),
    bands,
    chart,
  );
  return scene;
}

function bondView(rows) {
  const scene = el("section"),
    markers = [];
  const times = rows.map((row) => row[0]);
  const best = rows.reduce((a, b) => (a[1] < b[1] ? a : b));
  const diagram = svg("svg", {
    viewBox: "0 0 600 138",
    role: "img",
    "aria-label": "Separation of two hydrogen atoms",
  });
  const bond = svg("line", {
    y1: 69,
    y2: 69,
    stroke: "#526273",
    "stroke-width": 4,
  });
  diagram.append(bond);
  const atoms = [-1, 1].map((sign) => {
    const atom = svg("g", {});
    for (const r of [48, 35, 24])
      atom.append(
        svg("circle", { r, fill: "#7bd9c4", opacity: r === 24 ? 1 : 0.12 }),
      );
    atom.append(
      svg("text", { x: 0, y: 5, "text-anchor": "middle", class: "atom" }, "H"),
    );
    diagram.append(atom);
    return (d) => {
      const x = 300 + sign * 105 * d;
      atom.setAttribute("transform", "translate(" + x + " 69)");
      bond.setAttribute(sign < 0 ? "x1" : "x2", x);
    };
  });
  const chart = energyChart(
    ["VQE", "Hartree–Fock"].map((label, j) => ({
      label,
      times,
      energies: rows.map((r) => r[j + 1]),
    })),
    "H–H separation (Å)",
    "Energy (Ha)",
    markers,
    true,
  );
  const jump = el("button", "Lowest sampled energy · " + best[0] + " Å");
  const controls = player(rows.length, (i) => {
    const [distance, vqe, hf] = rows[i];
    atoms.forEach((move) => move(distance));
    markers.forEach((move) => move(i));
    return (
      distance.toFixed(2) +
      " Å · VQE " +
      vqe.toFixed(6) +
      " Ha · HF " +
      hf.toFixed(6) +
      " Ha"
    );
  });
  jump.onclick = () => {
    const slider = controls.querySelector("input[type=range]");
    slider.value = rows.indexOf(best);
    slider.dispatchEvent(new Event("input"));
  };
  scene.append(
    el("h2", "H₂ · Bond scan"),
    el(
      "p",
      "Stretch the bond and compare an optimised double excitation with the Hartree–Fock reference. Each point represents a separate geometry.",
      "muted",
    ),
    controls,
    diagram,
    chart,
    jump,
  );
  return scene;
}

function landscapeView({ surface, paths }) {
  const scene = el("section"),
    canvas = el("canvas");
  canvas.width = 1440;
  canvas.height = 880;
  canvas.setAttribute(
    "aria-label",
    "Energy surface over single and double excitation angles, with two gradient descent paths",
  );
  const c = canvas.getContext("2d");
  c.scale(2, 2);
  const angle = el("input");
  Object.assign(angle, { type: "range", min: -180, max: 180, value: 32 });
  const label = el("label", "Rotate surface");
  label.append(angle);
  const low = Math.min(...surface.flat()),
    high = Math.max(...surface.flat());
  const size = surface.length - 1;
  const norm = (e) => (e - low) / (high - low);
  let frame = 0;
  function draw() {
    const yaw = (angle.value * Math.PI) / 180,
      cos = Math.cos(yaw),
      sin = Math.sin(yaw);
    function project(a, b, e) {
      const x = a / Math.PI,
        y = b / Math.PI,
        depth = sin * x + cos * y;
      return [
        360 + 210 * (cos * x - sin * y),
        282 + 94 * depth - 145 * norm(e),
        depth,
      ];
    }
    c.clearRect(0, 0, 720, 440);
    const grid = surface.map((row, j) =>
      row.map((e, i) =>
        project(
          Math.PI * ((2 * i) / size - 1),
          Math.PI * ((2 * j) / size - 1),
          e,
        ),
      ),
    );
    const tiles = [];
    for (let j = 0; j < size; j++)
      for (let i = 0; i < size; i++) {
        const vertices = [
          grid[j][i],
          grid[j][i + 1],
          grid[j + 1][i + 1],
          grid[j + 1][i],
        ];
        tiles.push({ vertices, depth: vertices[0][2], z: norm(surface[j][i]) });
      }
    function line(points) {
      c.beginPath();
      for (const [x, y] of points) c.lineTo(x, y);
    }
    c.strokeStyle = "#10202e80";
    c.lineWidth = 0.65;
    for (const { vertices, z } of tiles.sort((a, b) => a.depth - b.depth)) {
      line(vertices);
      c.closePath();
      c.fillStyle = "hsl(" + (169 + 95 * z) + " 46% " + (34 + 24 * z) + "%)";
      c.fill();
      c.stroke();
    }
    c.font = "15px system-ui";
    c.textAlign = "center";
    c.fillStyle = "#d1e0ed";
    for (const [a, b, name] of [
      [1, 0, "+π α"],
      [-1, 0, "−π α"],
      [0, 1, "+π β"],
      [0, -1, "−π β"],
    ]) {
      const [x, y] = project(
        a * Math.PI,
        b * Math.PI,
        surface[((b + 1) * size) / 2][((a + 1) * size) / 2],
      );
      c.fillText(
        name,
        x + 30 * (cos * a - sin * b),
        y + 24 * (sin * a + cos * b) + 4,
      );
    }
    paths.forEach((path, k) => {
      const points = path.slice(0, frame + 1).map((p) => project(...p));
      const [x, y] = points.at(-1);
      const color = k ? "#ffb97c" : "#ffffff";
      line(points);
      c.lineWidth = 3;
      c.strokeStyle = color;
      c.stroke();
      c.beginPath();
      c.arc(x, y, 7, 0, 2 * Math.PI);
      c.fillStyle = color;
      c.fill();
      c.strokeStyle = "#142331";
      c.stroke();
      c.fillText(k ? "B" : "A", x, y - 13);
    });
  }
  angle.oninput = draw;
  const readout = el("div", undefined, "sample");
  const controls = player(
    paths[0].length,
    (i) => {
      frame = i;
      draw();
      readout.textContent = paths
        .map(
          (p, k) =>
            (k ? "B" : "A") +
            " (α, β) = (" +
            p[i]
              .slice(0, 2)
              .map((x) => x.toFixed(3))
              .join(", ") +
            ")",
        )
        .join("   ·   ");
      return (
        "Step " +
        i +
        " · A " +
        paths[0][i][2].toFixed(6) +
        " Ha · B " +
        paths[1][i][2].toFixed(6) +
        " Ha"
      );
    },
    240,
  );
  scene.append(
    el("h2", "H₂ · Optimisation landscape"),
    el(
      "p",
      "Two gradient descents start at different angles at 0.74 Å. The single excitation α acts on wires 0 and 2, then the double excitation β acts on all four. Angles are in radians.",
      "muted",
    ),
    controls,
    canvas,
    readout,
    label,
    el(
      "p",
      "Mesh energies range from " +
        low.toFixed(4) +
        " Ha (teal) to " +
        high.toFixed(4) +
        " Ha (violet). White and amber trails are overlaid for visibility.",
      "muted",
    ),
  );
  return scene;
}

const scene = document.querySelector("#scene"),
  nav = document.querySelector("#scenes");
try {
  const response = await fetch("/api/replays/gallery");
  if (!response.ok) throw new Error("Replay data unavailable");
  const data = await response.json();
  const views = [
    ["Bond scan", () => bondView(data.scan)],
    ["VQE convergence", () => optimizerView(data.preparation)],
    ["Imaginary time", () => imaginaryView(data.preparation)],
    ["Real-time dynamics", () => dynamicsView(data.dynamics, "dynamics")],
    ["Circuit growth", () => growthView(data.adapt)],
    ["3D landscape", () => landscapeView(data.landscape)],
    ["Quantum state", () => dynamicsView(data.dynamics, "state")],
  ];
  for (const [name, build] of views) {
    const button = el("button", name);
    button.onclick = () => {
      for (const b of nav.children)
        b.setAttribute("aria-pressed", String(b === button));
      scene.replaceChildren(build());
      if (name === "Circuit growth")
        scene.prepend(
          el(
            "p",
            "H₄ square · 8 qubits · UCCSD pool · 4 operator budget",
            "eyebrow",
          ),
        );
      if (name === "Real-time dynamics" || name === "Quantum state")
        scene.prepend(
          el(
            "p",
            "H₂ · VarQRTE · StronglyEntanglingLayers · seed 0",
            "eyebrow",
          ),
        );
    };
    nav.append(button);
  }
  nav.firstChild.click();
} catch (error) {
  scene.textContent = error.message;
}
