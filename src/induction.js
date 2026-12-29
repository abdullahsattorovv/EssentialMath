/** Browser inference for the transformer trained by experiments/induction.py. */
import { softmax } from './attention.js';
import { rng } from './random.js';

const times = (X, W) => X.map((row) => W[0].map((_, j) => row.reduce((s, v, i) => s + v * W[i][j], 0)));

/** `ablate` holds head names such as "0.1"; an ablated head contributes nothing. */
export function transformer(p, tokens, ablate = new Set()) {
  let x = tokens.map((t, i) => p.E[t].map((v, d) => v + p.P[i][d]));
  const attn = {};
  for (let l = 0; l < 2; l++) {
    const [q, k, v] = ['Q', 'K', 'V'].map((m) => times(x, p[m + l]));
    const half = q[0].length / 2;
    const out = tokens.map(() => []);
    for (let h = 0; h < 2; h++) {
      const cut = (row) => row.slice(h * half, (h + 1) * half);
      const keys = k.map(cut);
      attn[`${l}.${h}`] = q.map((row, i) => {
        const query = cut(row);
        const w = softmax(keys.slice(0, i + 1).map((key) => key.reduce((s, kv, d) => s + kv * query[d], 0) / Math.sqrt(half)));
        for (let d = 0; d < half; d++) {
          out[i][h * half + d] = ablate.has(`${l}.${h}`) ? 0 : w.reduce((s, wj, j) => s + wj * v[j][h * half + d], 0);
        }
        return tokens.map((_, j) => w[j] ?? 0);
      });
    }
    const mixed = times(out, p[`O${l}`]);
    x = x.map((row, i) => row.map((value, d) => value + mixed[i][d]));
  }
  return { logits: times(x, p.U), attn };
}

/** A block of distinct symbols, repeated to fill `length` positions. */
export function repeated(period, seed, length = 18, vocab = 20) {
  const random = rng(seed);
  const pool = Array.from({ length: vocab }, (_, i) => i);
  const block = Array.from({ length: period }, () => pool.splice(Math.floor(random() * pool.length), 1)[0]);
  return Array.from({ length }, (_, i) => block[i % period]);
}

/** Next-symbol accuracy on positions whose answer has appeared before. */
export function accuracy(p, ablate, trials = 100) {
  let right = 0;
  let total = 0;
  for (let n = 0; n < trials; n++) {
    const period = 5 + (n % 5);
    const seq = repeated(period, n + 1, 19);
    const { logits } = transformer(p, seq.slice(0, 18), ablate);
    for (let i = period - 1; i < 18; i++, total++) {
      if (logits[i].indexOf(Math.max(...logits[i])) === seq[i + 1]) right++;
    }
  }
  return right / total;
}
