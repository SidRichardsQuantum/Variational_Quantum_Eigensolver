import { el } from "./ui.mjs";
import { energyChart, svgNode as svg } from "./charts.mjs";

function button(label, action) {
  const b = el("button", label);
  b.type = "button";
  b.onclick = action;
  return b;
}

export function player(count, render, interval = 160) {
  const controls = el("div", undefined, "transport");
  const slider = el("input");
  Object.assign(slider, { type: "range", min: 0, max: count - 1, value: 0 });
  slider.setAttribute("aria-label", "Replay frame");
  const speed = el("select");
  speed.setAttribute("aria-label", "Playback speed");
  for (const rate of [0.25, 0.5, 1, 2, 4])
    speed.add(new Option(rate + "×", rate));
  speed.value = "1";
  const loop = el("input");
  loop.type = "checkbox";
  const label = el("label");
  label.append(loop, "Loop");
  let timer;
  const readout = el("output");
  function pause() {
    clearTimeout(timer);
    timer = null;
    play.textContent = "Play";
  }
  function seek(i) {
    slider.value = i;
    readout.textContent = render(slider.valueAsNumber);
    back.disabled = slider.valueAsNumber === 0;
    next.disabled = slider.valueAsNumber === count - 1;
  }
  function schedule() {
    const duration =
      typeof interval === "function"
        ? interval(slider.valueAsNumber)
        : interval;
    timer = setTimeout(tick, duration / Number(speed.value));
  }
  function tick() {
    if (
      !controls.isConnected ||
      controls.closest("dialog:not([open])") ||
      document.hidden
    )
      return pause();
    seek((slider.valueAsNumber + 1) % count);
    if (next.disabled && !loop.checked) pause();
    else schedule();
  }
  const play = button("Play", () => {
    if (timer) return pause();
    if (next.disabled) seek(0);
    play.textContent = "Pause";
    schedule();
  });
  play.className = "primary";
  play.disabled = count < 2;
  const step = (delta) => {
    pause();
    seek(slider.valueAsNumber + delta);
  };
  const back = button("Previous", () => step(-1)),
    next = button("Next", () => step(1));
  slider.oninput = () => step(0);
  controls.append(readout, slider, back, play, next, speed, label);
  seek(0);
  return controls;
}

function statePanel(root, data) {
  root.append(
    el("h3", "Computational basis"),
    el(
      "p",
      "Bar length shows probability. Each dial shows amplitude phase relative to the largest component at this frame. Wire 0 is the leftmost bit.",
      "muted",
    ),
  );
  const grid = el("div", undefined, "basis-grid");
  const cells = data.states_real[0].map((_, i) => {
    const cell = el("div");
    const dial = svg("svg", { viewBox: "0 0 32 32", "aria-hidden": true });
    const needle = svg("line", {
      x1: 16,
      y1: 16,
      stroke: "#e9c88a",
      "stroke-width": 2,
    });
    dial.append(
      svg("circle", { cx: 16, cy: 16, r: 14, stroke: "#526273", fill: "none" }),
      needle,
    );
    const bar = el("progress"),
      value = el("span"),
      bits = i.toString(2).padStart(4, "0");
    bar.setAttribute("aria-label", bits);
    cell.append(dial, el("code", "|" + bits + "⟩"), value, bar);
    grid.append(cell);
    return { bar, value, needle, cell };
  });
  root.append(grid);
  return (i) => {
    const x = data.states_real[i],
      y = data.states_imag[i];
    const p = x.map((v, j) => v * v + y[j] * y[j]);
    const k = p.indexOf(Math.max(...p));
    cells.forEach(({ bar, value, needle, cell }, j) => {
      bar.value = p[j];
      const angle = Math.atan2(y[j], x[j]) - Math.atan2(y[k], x[k]);
      const radius = p[j] < 1e-14 ? 0 : 12;
      needle.setAttribute("x2", 16 + radius * Math.cos(angle));
      needle.setAttribute("y2", 16 - radius * Math.sin(angle));
      const phase = Math.atan2(Math.sin(angle), Math.cos(angle));
      cell.title = radius
        ? "Relative phase " + phase.toFixed(4) + " rad"
        : "Negligible amplitude";
      value.textContent = (100 * p[j]).toFixed(2) + "%";
    });
  };
}

export function dynamicsView(data, mode = "both") {
  const root = el("section", undefined, "simulation");
  const times = data.times_au,
    updates = [];
  root.append(
    el(
      "h3",
      mode === "state" ? "H₂ · Quantum state evolution" : "Real-time evolution",
    ),
    el(
      "p",
      "Exact evolution starts from the same initial state. Fidelity is the squared overlap at each recorded time.",
      "muted",
    ),
  );
  const body = el("div");
  if (mode !== "dynamics" && data.states_real)
    updates.push(statePanel(body, data));
  if (mode !== "state") {
    const charts = el("div", undefined, "time-charts");
    for (const [key, label] of [
      ["energy_Ha", "Energy (Ha)"],
      ["Z0", "⟨Z₀⟩"],
      ["Z0Z1", "⟨Z₀Z₁⟩"],
      ["fidelity", "Fidelity"],
    ]) {
      const series =
        key === "fidelity"
          ? [{ energies: data.fidelity, times }]
          : [
              { label: "VarQRTE", energies: data.variational[key], times },
              { label: "Exact", energies: data.exact[key], times },
            ];
      const chart = energyChart(series, "Physical time (a.u.)", label, updates);
      const value = el("div", undefined, "sample");
      chart.prepend(value);
      updates.push(
        (i) =>
          (value.textContent =
            label +
            "  " +
            series.map((s) => s.energies[i].toFixed(7)).join(" / ")),
      );
      charts.append(chart);
    }
    body.prepend(charts);
  }
  root.append(
    player(times.length, (i) => {
      updates.forEach((update) => update(i));
      return (
        "t = " +
        Number(times[i].toPrecision(7)) +
        " a.u.   ·   Fidelity " +
        data.fidelity[i].toFixed(7)
      );
    }),
    body,
  );
  return root;
}

const opName = (op) => op.kind + " [" + op.wires.join(", ") + "]";
export function growthView(result) {
  const root = el("section", undefined, "simulation");
  const ops = result.selected_operators;
  const frames = [];
  for (const [outer, values] of result.inner_energies.entries()) {
    values.forEach((energy, inner) => frames.push({ outer, inner, energy }));
    if (result.max_gradients[outer] !== undefined)
      frames.push({ outer, energy: values.at(-1), score: true });
  }
  if (!frames.length) return root;
  const circuit = el("div", undefined, "circuit"),
    pool = el("div");
  const markers = [];
  const chart = energyChart(
    [{ energies: frames.map((f) => f.energy) }],
    "Replay frame",
    "Energy (Ha)",
    markers,
  );
  let previous = -1;
  function draw(outer) {
    const n = result.num_qubits;
    const width = Math.max(500, 75 + outer * 86);
    const diagram = svg("svg", {
      viewBox: "0 0 " + width + " " + (n * 28 + 30),
      role: "img",
      "aria-label": "Circuit with " + outer + " excitations",
    });
    diagram.style.minWidth = width + "px";
    for (let wire = 0; wire < n; wire++) {
      const y = 32 + 28 * wire;
      diagram.append(
        svg("text", { x: 10, y: y + 4 }, "q" + wire),
        svg("line", {
          x1: 45,
          x2: width - 12,
          y1: y,
          y2: y,
          stroke: "#526273",
        }),
      );
    }
    ops.slice(0, outer).forEach((op, j) => {
      const x = 90 + j * 86,
        color = j === outer - 1 ? "#e9c88a" : "#7bd9c4";
      const ys = op.wires.map((w) => 32 + w * 28);
      diagram.append(
        svg(
          "text",
          { x, y: 14, "text-anchor": "middle" },
          op.kind + " " + (j + 1),
        ),
        svg("line", {
          x1: x,
          x2: x,
          y1: Math.min(...ys),
          y2: Math.max(...ys),
          stroke: color,
          "stroke-width": 2,
        }),
      );
      for (const cy of ys)
        diagram.append(svg("circle", { cx: x, cy, r: 6, fill: color }));
    });
    circuit.replaceChildren(diagram);
  }
  root.append(
    el("h3", "ADAPT-VQE · Circuit growth"),
    el(
      "p",
      "Each column joins the wires of one excitation after reference preparation. Gold marks the newest operator.",
      "muted",
    ),
    player(
      frames.length,
      (i) => {
        const { outer, energy, score, inner } = frames[i];
        markers.forEach((update) => update(i));
        if (previous !== outer) {
          draw(outer);
          previous = outer;
          pool.replaceChildren();
        }
        if (score) {
          const best = result.max_gradients[outer];
          const scores = result.pool_scores?.[outer] ?? [];
          const title = ops[outer]
            ? "Next operator · " + opName(ops[outer])
            : "Selection stopped";
          pool.replaceChildren(
            el("strong", title),
            el(
              "p",
              best < 0
                ? "Pool exhausted"
                : "Maximum |gradient| = " + best.toPrecision(5),
            ),
          );
          const list = el("div", undefined, "scores");
          for (const op of [...scores].sort(
            (a, b) => b.magnitude - a.magnitude,
          )) {
            const row = el("div"),
              bar = el("progress");
            bar.max = best || 1;
            bar.value = op.magnitude;
            const chosen = ops[outer] && opName(op) === opName(ops[outer]);
            row.append(
              el("span", (chosen ? "✓ " : "") + opName(op)),
              bar,
              el("code", op.magnitude.toPrecision(3)),
            );
            list.append(row);
          }
          pool.append(list);
        } else
          pool.replaceChildren(
            el(
              "span",
              outer
                ? "Optimising " +
                    outer +
                    " operators · " +
                    opName(ops[outer - 1])
                : "Reference preparation",
            ),
          );
        return (
          "Outer " +
          outer +
          " · " +
          (score ? "Score pool" : "Inner " + inner) +
          " · " +
          energy.toFixed(7) +
          " Ha"
        );
      },
      (i) => (frames[i].score ? 2000 : 300),
    ),
    circuit,
    pool,
    chart,
  );
  return root;
}

export function convergenceView(series, axis, reference) {
  const root = el("section", undefined, "simulation"),
    updates = [];
  const count = series[0].energies.length;
  const curves = series.map((s) => ({ ...s, reveal: reference !== undefined }));
  if (reference !== undefined)
    curves.push({
      label: "Exact ground",
      energies: Array(count).fill(reference),
    });
  const chart = energyChart(curves, axis, "Energy (Ha)", updates);
  const sample = el("div", undefined, "sample");
  const controls = player(
    count,
    (i) => {
      updates.forEach((update) => update(i));
      sample.textContent = series
        .map((s) => {
          const energy = s.energies[i];
          const offset =
            reference === undefined
              ? energy - s.energies[0]
              : energy - reference;
          return (
            s.label +
            "  " +
            energy.toFixed(7) +
            " Ha  (" +
            (offset * 1000).toFixed(4) +
            " mHa " +
            (reference === undefined ? "from start" : "above ground") +
            ")"
          );
        })
        .join("\n");
      return axis + " " + i + " / " + (count - 1);
    },
    240,
  );
  root.append(controls, sample, chart);
  return root;
}
