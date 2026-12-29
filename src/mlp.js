/** Binary-classification MLP: tanh hidden layers, sigmoid output, cross-entropy loss. */
import { rng, gaussian } from './random.js';
import { OPTIMIZERS } from './optim.js';

export class MLP {
  constructor(sizes, seed = 1) {
    const random = rng(seed);
    this.sizes = sizes;
    this.params = [];
    this.layers = sizes.slice(1).map((out, l) => {
      const inp = sizes[l];
      const w = this.params.length;
      const scale = Math.sqrt(1 / inp); // LeCun initialisation, suited to tanh
      for (let i = 0; i < inp * out; i++) this.params.push(gaussian(random) * scale);
      const b = this.params.length;
      for (let i = 0; i < out; i++) this.params.push(0);
      return { inp, out, w, b };
    });
  }

  /** Returns the activations of every layer; the last one is the output logit. */
  forward(x) {
    const acts = [x];
    this.layers.forEach(({ inp, out, w, b }, l) => {
      const prev = acts[l];
      const next = new Array(out);
      for (let j = 0; j < out; j++) {
        let z = this.params[b + j];
        for (let i = 0; i < inp; i++) z += this.params[w + j * inp + i] * prev[i];
        next[j] = l === this.layers.length - 1 ? z : Math.tanh(z);
      }
      acts.push(next);
    });
    return acts;
  }

  predict(x) {
    return 1 / (1 + Math.exp(-this.forward(x).at(-1)[0]));
  }

  /** Mean loss and its gradient over a batch, computed by backpropagation. */
  lossAndGrad(xs, ys) {
    const grad = new Array(this.params.length).fill(0);
    let loss = 0;
    xs.forEach((x, n) => {
      const acts = this.forward(x);
      const z = acts.at(-1)[0];
      // Numerically stable binary cross-entropy computed from the logit.
      loss += Math.max(z, 0) - z * ys[n] + Math.log1p(Math.exp(-Math.abs(z)));
      let delta = [1 / (1 + Math.exp(-z)) - ys[n]];
      for (let l = this.layers.length - 1; l >= 0; l--) {
        const { inp, out, w, b } = this.layers[l];
        const prev = acts[l];
        const back = new Array(inp).fill(0);
        for (let j = 0; j < out; j++) {
          grad[b + j] += delta[j];
          for (let i = 0; i < inp; i++) {
            grad[w + j * inp + i] += delta[j] * prev[i];
            back[i] += delta[j] * this.params[w + j * inp + i];
          }
        }
        if (l > 0) delta = back.map((d, i) => d * (1 - prev[i] ** 2));
      }
    });
    return { loss: loss / xs.length, grad: grad.map((g) => g / xs.length) };
  }

  /** Largest relative error between backprop and central finite differences. */
  gradientCheck(xs, ys, h = 1e-5) {
    const { grad } = this.lossAndGrad(xs, ys);
    let worst = 0;
    for (let i = 0; i < this.params.length; i++) {
      const keep = this.params[i];
      this.params[i] = keep + h;
      const up = this.lossAndGrad(xs, ys).loss;
      this.params[i] = keep - h;
      const down = this.lossAndGrad(xs, ys).loss;
      this.params[i] = keep;
      const numeric = (up - down) / (2 * h);
      const denom = Math.max(Math.abs(numeric) + Math.abs(grad[i]), 1e-6);
      worst = Math.max(worst, Math.abs(numeric - grad[i]) / denom);
    }
    return worst;
  }

  trainer(lr) {
    const step = OPTIMIZERS.adam(lr);
    return (xs, ys) => {
      const { loss, grad } = this.lossAndGrad(xs, ys);
      step(this.params, grad);
      return loss;
    };
  }

  accuracy(xs, ys) {
    return xs.filter((x, i) => (this.predict(x) > 0.5) === (ys[i] === 1)).length / xs.length;
  }
}

/** Toy 2-D datasets, split into train and held-out test sets. */
export function makeDataset(kind, n = 240, noise = 0.08, seed = 7) {
  const random = rng(seed);
  const points = [];
  for (let i = 0; i < n; i++) {
    const y = i % 2;
    const t = random();
    let a;
    let b;
    if (kind === 'moons') {
      const th = Math.PI * t;
      a = y ? 0.33 - 0.67 * Math.cos(th) : -0.33 + 0.67 * Math.cos(th);
      b = y ? 0.17 - 0.67 * Math.sin(th) : -0.17 + 0.67 * Math.sin(th);
    } else if (kind === 'circles') {
      const th = 2 * Math.PI * t;
      const r = y ? 0.35 : 0.8;
      a = r * Math.cos(th);
      b = r * Math.sin(th);
    } else if (kind === 'spiral') {
      const r = 0.1 + 0.8 * t;
      const th = 3 * Math.PI * t + y * Math.PI;
      a = r * Math.cos(th);
      b = r * Math.sin(th);
    } else {
      a = 1.6 * t - 0.8;
      b = 1.6 * random() - 0.8;
      a += 0.08 * Math.sign(a); // margin around the XOR axes
      b += 0.08 * Math.sign(b);
    }
    const label = kind === 'xor' ? Number(a * b > 0) : y;
    points.push({ x: [a + noise * gaussian(random), b + noise * gaussian(random)], y: label });
  }
  // Shuffle before splitting so both classes appear in both sets.
  for (let i = points.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [points[i], points[j]] = [points[j], points[i]];
  }
  const cut = Math.floor(n * 0.75);
  const pack = (s) => ({ xs: s.map((p) => p.x), ys: s.map((p) => p.y) });
  return { train: pack(points.slice(0, cut)), test: pack(points.slice(cut)) };
}
