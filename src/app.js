import { SURFACES, trajectory } from './optim.js';
import { MLP, makeDataset } from './mlp.js';
import { attention, embed, meanEntropy } from './attention.js';
import { GridWorld, CELL } from './mdp.js';
import { predict, downsample } from './digits.js';

import { tokenize, nextCounts, distribution, sample } from './lm.js';
import { lessons } from './learn.js';
import { interpretability, trackSection } from './lab.js';

const $ = (id) => document.getElementById(id);
const INK = '#132238';
const BLUE = '#1f5fd1';
const ORANGE = '#d9481f';
const TEAL = '#0b7a7c';
const PLUM = '#7a3e9d';
const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;

const mix = (a, b, t) => a.map((v, i) => Math.round(v + (b[i] - v) * Math.min(1, Math.max(0, t))));
const rgb = (c) => `rgb(${c.join(',')})`;
const pointer = (canvas, e) => {
  const r = canvas.getBoundingClientRect();
  return [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height];
};

function linePlot(canvas, series) {
  const c = canvas.getContext('2d');
  const all = series.flatMap((s) => s.values);
  c.clearRect(0, 0, canvas.width, canvas.height);
  if (all.length < 2) return;
  const lo = Math.min(...all);
  const span = Math.max(...all) - lo || 1;
  for (const { values, color, dash = [] } of series) {
    c.beginPath();
    values.forEach((v, i) => {
      const x = 4 + (i / Math.max(1, values.length - 1)) * (canvas.width - 8);
      const y = canvas.height - 6 - ((v - lo) / span) * (canvas.height - 12);
      if (i) c.lineTo(x, y); else c.moveTo(x, y);
    });
    c.setLineDash(dash);
    c.strokeStyle = color;
    c.lineWidth = 2;
    c.stroke();
  }
  c.setLineDash([]);
}

// ---------- Optimizer race ----------
function optimizers() {
  const canvas = $('surface');
  const c = canvas.getContext('2d');
  const { width: W, height: H } = canvas;
  // Base step sizes are tuned per surface; the slider scales them together.
  const BASE = {
    valley: { sgd: 0.05, momentum: 0.008, rmsprop: 0.05, adam: 0.15 },
    rosenbrock: { sgd: 0.001, momentum: 0.0002, rmsprop: 0.01, adam: 0.08 },
    himmelblau: { sgd: 0.008, momentum: 0.002, rmsprop: 0.05, adam: 0.2 },
  };
  const COLORS = { sgd: ORANGE, momentum: PLUM, rmsprop: TEAL, adam: BLUE };
  const NAMES = { sgd: 'Gradient descent', momentum: 'Momentum', rmsprop: 'RMSProp', adam: 'Adam' };
  let key = 'valley';
  let start = SURFACES[key].start;
  let background;
  let frame;

  for (const [value, s] of Object.entries(SURFACES)) $('surf').add(new Option(s.label, value));

  const toPx = ([x, y]) => {
    const [x0, x1, y0, y1] = SURFACES[key].domain;
    return [((x - x0) / (x1 - x0)) * W, H - ((y - y0) / (y1 - y0)) * H];
  };

  function paintSurface() {
    const { f, domain: [x0, x1, y0, y1], min } = SURFACES[key];
    const cell = 4;
    const levels = [];
    let top = 0;
    for (let px = 0; px < W; px += cell) {
      for (let py = 0; py < H; py += cell) {
        const v = Math.log1p(f(x0 + (px / W) * (x1 - x0), y1 - (py / H) * (y1 - y0)));
        levels.push([px, py, v]);
        top = Math.max(top, v);
      }
    }
    for (const [px, py, v] of levels) {
      const band = Math.floor((v / top) * 16) / 16;
      c.fillStyle = rgb(mix([255, 255, 255], [134, 163, 196], band));
      c.fillRect(px, py, cell, cell);
    }
    c.fillStyle = INK;
    c.font = '22px serif';
    for (const m of min) {
      const [x, y] = toPx(m);
      c.fillText('★', x - 10, y + 8);
    }
    background = c.getImageData(0, 0, W, H);
  }

  function run() {
    cancelAnimationFrame(frame);
    const surface = SURFACES[key];
    const scale = 10 ** Number($('lr').value);
    $('lrOut').textContent = `×${scale.toFixed(2)}`;
    const runs = Object.entries(BASE[key]).map(([name, lr]) => ({
      name, lr: lr * scale, path: trajectory(surface, name, lr * scale, 600, start),
    }));
    $('scores').innerHTML = runs.map(({ name, lr, path }) => {
      const loss = surface.f(...path.at(-1));
      const text = path.length < 601 || loss > surface.f(...start) * 10 ? 'diverged' : loss.toExponential(2);
      return `<tr><td><i style="background:${COLORS[name]}"></i>${NAMES[name]}</td><td>${lr.toPrecision(2)}</td><td>${text}</td></tr>`;
    }).join('');

    let k = reduced ? 600 : 1;
    const draw = () => {
      c.putImageData(background, 0, 0);
      for (const { name, path } of runs) {
        const shown = path.slice(0, k + 1);
        c.beginPath();
        shown.forEach((p, i) => (i ? c.lineTo(...toPx(p)) : c.moveTo(...toPx(p))));
        c.strokeStyle = COLORS[name];
        c.lineWidth = 2.5;
        c.stroke();
        c.beginPath();
        c.arc(...toPx(shown.at(-1)), 6, 0, 7);
        c.fillStyle = COLORS[name];
        c.fill();
      }
      if (k < 600) {
        k += 3;
        frame = requestAnimationFrame(draw);
      }
    };
    draw();
  }

  $('surf').onchange = (e) => {
    key = e.target.value;
    start = SURFACES[key].start;
    paintSurface();
    run();
  };
  $('lr').oninput = run;
  $('race').onclick = run;
  canvas.onclick = (e) => {
    const [u, v] = pointer(canvas, e);
    const [x0, x1, y0, y1] = SURFACES[key].domain;
    start = [x0 + u * (x1 - x0), y1 - v * (y1 - y0)];
    run();
  };
  paintSurface();
  run();
}

// ---------- Neural network ----------
function network() {
  const canvas = $('boundary');
  const c = canvas.getContext('2d');
  const S = canvas.width;
  const R = 1.25;
  let net;
  let data;
  let step;
  let history;
  let running = false;
  const toPx = ([x, y]) => [((x + R) / (2 * R)) * S, S - ((y + R) / (2 * R)) * S];

  function draw(note = '') {
    const cell = 8;
    for (let px = 0; px < S; px += cell) {
      for (let py = 0; py < S; py += cell) {
        const p = net.predict([((px + 4) / S) * 2 * R - R, R - ((py + 4) / S) * 2 * R]);
        c.fillStyle = rgb(p < 0.5
          ? mix([243, 170, 148], [255, 255, 255], p * 2)
          : mix([255, 255, 255], [150, 182, 238], p * 2 - 1));
        c.fillRect(px, py, cell, cell);
      }
    }
    for (const [set, hollow] of [[data.train, false], [data.test, true]]) {
      set.xs.forEach((x, i) => {
        c.beginPath();
        c.arc(...toPx(x), 4.5, 0, 7);
        c.fillStyle = c.strokeStyle = set.ys[i] ? BLUE : ORANGE;
        c.lineWidth = 2;
        if (hollow) c.stroke(); else c.fill();
      });
    }
    const acc = (s) => `${(100 * net.accuracy(s.xs, s.ys)).toFixed(1)}%`;
    const loss = history.at(-1);
    $('stats').textContent = note || `Step ${history.length}. Loss ${loss === undefined ? '–' : loss.toFixed(3)}. Train ${acc(data.train)}, test ${acc(data.test)}. ${net.params.length} parameters.`;
    linePlot($('loss'), [{ values: history, color: INK }]);
  }

  function reset() {
    running = false;
    $('train').textContent = 'Train';
    $('widthOut').textContent = $('width').value;
    $('depthOut').textContent = $('depth').value;
    data = makeDataset($('data').value);
    net = new MLP([2, ...Array(Number($('depth').value)).fill(Number($('width').value)), 1]);
    step = net.trainer(0.03);
    history = [];
    draw();
  }

  function loop() {
    if (!running) return;
    for (let i = 0; i < 5; i++) history.push(step(data.train.xs, data.train.ys));
    draw();
    if (history.length >= 1500) {
      running = false;
      $('train').textContent = 'Train';
      return;
    }
    requestAnimationFrame(loop);
  }

  $('train').onclick = () => {
    running = !running;
    $('train').textContent = running ? 'Pause' : 'Train';
    if (running && history.length >= 1500) history = [];
    loop();
  };
  $('reset').onclick = reset;
  $('check').onclick = () => {
    running = false;
    $('train').textContent = 'Train';
    const err = net.gradientCheck(data.train.xs.slice(0, 20), data.train.ys.slice(0, 20));
    draw(`Gradient check: largest relative error ${err.toExponential(1)} against finite differences.`);
  };
  for (const id of ['data', 'width', 'depth']) $(id).oninput = reset;
  reset();
}

// ---------- Digit recognizer ----------
async function digits() {
  const pad = $('pad');
  const c = pad.getContext('2d', { willReadFrequently: true });
  const load = async (name) => {
    const res = await fetch(`model/${name}.json`);
    if (!res.ok) throw new Error(res.status);
    return res.json();
  };
  let model;
  let results;
  try {
    [model, results] = await Promise.all([load('digits'), load('results')]);
  } catch {
    $('guess').textContent = 'The model could not be loaded. Reload the page to try again.';
    return;
  }

  const pct = (v) => `${(100 * v).toFixed(1)}%`;
  const NAMES = {
    majority: 'Always guess the most common digit',
    logistic_regression: 'Logistic regression',
    mlp: 'Neural network',
    mlp_augmented: 'Neural network with shift augmentation (used here)',
  };
  $('results').innerHTML = Object.entries(results.models).map(([key, m]) =>
    `<tr><td>${NAMES[key]}</td><td>${pct(m.test_mean)}${m.test_std ? ` ± ${pct(m.test_std)}` : ''}</td><td>${pct(m.shifted_mean)}</td></tr>`).join('');
  const s = results.shipped;
  $('summary').textContent = `The model running here scores ${pct(s.test_accuracy)} on ${results.split.test} test images (95% bootstrap interval ${pct(s.ci95[0])} to ${pct(s.ci95[1])}). Network rows are means over five seeds.`;

  const bars = (p) => {
    $('probs').innerHTML = p.map((v, d) => `<li><span>${d}</span><i style="width:${100 * v}%"></i><span>${(100 * v).toFixed(0)}%</span></li>`).join('');
  };

  function read() {
    const { width: S } = pad;
    const alpha = c.getImageData(0, 0, S, S).data;
    let [x0, y0, x1, y1] = [S, S, -1, -1];
    for (let y = 0; y < S; y++) {
      for (let x = 0; x < S; x++) {
        if (alpha[(y * S + x) * 4 + 3] > 127) {
          [x0, y0, x1, y1] = [Math.min(x0, x), Math.min(y0, y), Math.max(x1, x), Math.max(y1, y)];
        }
      }
    }
    if (x1 < 0) return;
    // Scale the ink's bounding box to fill 32x32, keeping its aspect ratio.
    const w = x1 - x0 + 1;
    const h = y1 - y0 + 1;
    const k = 32 / Math.max(w, h);
    const small = Object.assign(document.createElement('canvas'), { width: 32, height: 32 });
    const sc = small.getContext('2d');
    sc.drawImage(pad, x0, y0, w, h, (32 - w * k) / 2, (32 - h * k) / 2, w * k, h * k);
    const px = sc.getImageData(0, 0, 32, 32).data;
    const x = downsample(Array.from({ length: 1024 }, (_, i) => px[i * 4 + 3] > 100));

    const view = $('seen').getContext('2d');
    view.clearRect(0, 0, 8, 8);
    x.forEach((v, i) => {
      view.fillStyle = `rgba(19,34,56,${v})`;
      view.fillRect(i % 8, Math.floor(i / 8), 1, 1);
    });
    const p = predict(model, x);
    const best = p.indexOf(Math.max(...p));
    $('guess').textContent = `The model reads this as ${best}, with ${(100 * p[best]).toFixed(0)}% confidence.`;
    bars(p);
  }

  let last = null;
  const at = (e) => pointer(pad, e).map((v) => v * pad.width);
  const stroke = (from, to) => {
    c.lineCap = 'round';
    c.lineWidth = 24;
    c.strokeStyle = INK;
    c.beginPath();
    c.moveTo(...from);
    c.lineTo(...to);
    c.stroke();
  };
  pad.onpointerdown = (e) => {
    pad.setPointerCapture(e.pointerId);
    last = at(e);
    stroke(last, last);
  };
  pad.onpointermove = (e) => {
    if (!last) return;
    const next = at(e);
    stroke(last, next);
    last = next;
  };
  pad.onpointerup = pad.onpointercancel = () => {
    if (last) read();
    last = null;
  };
  $('clear').onclick = () => {
    c.clearRect(0, 0, pad.width, pad.height);
    $('seen').getContext('2d').clearRect(0, 0, 8, 8);
    $('probs').innerHTML = '';
    $('guess').textContent = 'Draw a digit from 0 to 9.';
  };
}

// ---------- Attention ----------
function attentionView() {
  const canvas = $('heat');
  const c = canvas.getContext('2d');

  function run() {
    const tokens = $('sentence').value.trim().split(/\s+/).filter(Boolean).slice(0, 10);
    const temperature = Number($('temp').value);
    $('tempOut').textContent = temperature.toFixed(1);
    c.clearRect(0, 0, canvas.width, canvas.height);
    if (!tokens.length) {
      $('entropy').textContent = 'Type a sentence to see its attention matrix.';
      return;
    }
    const X = embed(tokens);
    const { weights } = attention(X, X, X, { causal: $('causal').checked, scale: $('scale').checked, temperature });
    const pad = 90;
    const size = (canvas.width - pad - 6) / tokens.length;
    c.font = '14px system-ui';
    weights.forEach((row, i) => row.forEach((w, j) => {
      c.fillStyle = rgb(mix([255, 255, 255], [19, 60, 140], Math.sqrt(w)));
      c.fillRect(pad + j * size, pad + i * size, size - 2, size - 2);
      c.fillStyle = w > 0.25 ? '#fff' : INK;
      c.textAlign = 'center';
      if (w > 0.005) c.fillText(w.toFixed(2), pad + j * size + size / 2, pad + i * size + size / 2 + 4);
    }));
    c.fillStyle = INK;
    tokens.forEach((t, i) => {
      const label = t.length > 10 ? `${t.slice(0, 9)}…` : t;
      c.textAlign = 'right';
      c.fillText(label, pad - 8, pad + i * size + size / 2 + 4);
      c.save();
      c.translate(pad + i * size + size / 2 + 4, pad - 8);
      c.rotate(-Math.PI / 2);
      c.textAlign = 'left';
      c.fillText(label, 0, 0);
      c.restore();
    });
    $('entropy').textContent = `Mean row entropy: ${meanEntropy(weights).toFixed(2)} bits (uniform over ${tokens.length} words would be ${Math.log2(tokens.length).toFixed(2)}).`;
  }

  for (const id of ['sentence', 'temp', 'causal', 'scale']) $(id).oninput = run;
  run();
}

// ---------- Value iteration ----------
function gridWorld() {
  const canvas = $('grid');
  const c = canvas.getContext('2d');
  const world = new GridWorld(8, 6);
  [[2, 1], [2, 2], [2, 3], [5, 2], [5, 3], [5, 4]].forEach(([x, y]) => { world.cells[y * 8 + x] = CELL.WALL; });
  world.cells[7] = CELL.GOAL;
  world.cells[15] = CELL.PIT;

  function run() {
    const gamma = Number($('gamma').value);
    const slip = Number($('slip').value);
    $('gammaOut').textContent = gamma.toFixed(2);
    $('slipOut').textContent = slip.toFixed(2);
    const { V, policy, residuals } = world.solve({ gamma, slip, stepReward: -0.04 });
    const size = canvas.width / world.width;
    world.cells.forEach((type, s) => {
      const x = (s % world.width) * size;
      const y = Math.floor(s / world.width) * size;
      const colour = type === CELL.WALL ? [19, 34, 56]
        : type === CELL.GOAL ? [11, 122, 124]
          : type === CELL.PIT ? [217, 72, 31]
            : mix([255, 255, 255], V[s] >= 0 ? [126, 196, 194] : [243, 170, 148], Math.abs(V[s]));
      c.fillStyle = rgb(colour);
      c.fillRect(x, y, size - 2, size - 2);
      c.textAlign = 'center';
      if (type === CELL.GOAL || type === CELL.PIT) {
        c.fillStyle = '#fff';
        c.font = '600 22px system-ui';
        c.fillText(type === CELL.GOAL ? '+1' : '−1', x + size / 2, y + size / 2 + 8);
      } else if (type === CELL.EMPTY) {
        c.fillStyle = INK;
        c.font = '28px system-ui';
        c.fillText('↑→↓←'[policy[s]], x + size / 2, y + size / 2 + 4);
        c.font = '12px system-ui';
        c.fillText(V[s].toFixed(2), x + size / 2, y + size - 10);
      }
    });
    const logs = residuals.filter((r) => r > 0).map(Math.log10);
    linePlot($('residual'), [
      { values: logs, color: INK },
      { values: logs.map((_, k) => logs[0] + k * Math.log10(gamma)), color: ORANGE, dash: [6, 5] },
    ]);
    $('sweeps').textContent = `Converged in ${residuals.length} sweeps (residual below 1e-8).`;
  }

  canvas.onclick = (e) => {
    const [u, v] = pointer(canvas, e);
    const x = Math.min(world.width - 1, Math.floor(u * world.width));
    const y = Math.min(world.height - 1, Math.floor(v * world.height));
    world.cells[y * world.width + x] = Number($('brush').value);
    run();
  };
  $('gamma').oninput = run;
  $('slip').oninput = run;
  run();
}

// ---------- Language sampling ----------
function sampling() {
  const next = () => {
    const options = { temperature: Number($('lmTemp').value), topK: Number($('topK').value), topP: Number($('topP').value) };
    const counts = nextCounts(tokenize($('corpus').value), tokenize($('prompt').value));
    return counts.size ? distribution(counts, options) : [];
  };
  const append = (word) => { $('prompt').value = `${$('prompt').value} ${word}`.trim(); };
  function render() {
    for (const id of ['lmTemp', 'topK', 'topP']) $(`${id}Out`).textContent = $(id).value;
    const items = next();
    $('next').replaceChildren(...items.slice(0, 8).map(([word, p]) => {
      const button = document.createElement('button');
      button.className = 'bar';
      button.style.setProperty('--p', `${100 * p}%`);
      button.textContent = `${word}  ${(100 * p).toFixed(0)}%`;
      button.onclick = () => { append(word); render(); };
      return button;
    }));
    if (!items.length) $('next').textContent = 'Add some training text to see predictions.';
  }
  $('generate').onclick = () => {
    for (let i = 0; i < 20; i++) {
      const items = next();
      if (!items.length) break;
      append(sample(items));
    }
    $('generated').textContent = $('prompt').value;
    render();
  };
  for (const id of ['corpus', 'prompt', 'lmTemp', 'topK', 'topP']) $(id).oninput = render;
  render();
}

optimizers();
sampling();
network();
attentionView();
gridWorld();
digits();
interpretability();
lessons();
trackSection();
