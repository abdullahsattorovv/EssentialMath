/** Scaled dot-product attention. Weights here are random, not trained. */
import { rng, gaussian } from './random.js';

export function softmax(values, temperature = 1) {
  const max = Math.max(...values);
  const exps = values.map((v) => Math.exp((v - max) / temperature));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}

export function attention(Q, K, V, { causal = false, scale = true, temperature = 1 } = {}) {
  const d = scale ? Math.sqrt(K[0].length) : 1;
  const weights = Q.map((q, i) => {
    const scores = K.map((k, j) =>
      causal && j > i ? -Infinity : q.reduce((s, qv, t) => s + qv * k[t], 0) / d);
    return softmax(scores, temperature);
  });
  const output = weights.map((row) =>
    V[0].map((_, t) => row.reduce((s, w, j) => s + w * V[j][t], 0)));
  return { weights, output };
}

/** Mean entropy of the attention rows in bits. Lower means sharper attention. */
export function meanEntropy(weights) {
  const H = weights.map((row) => row.reduce((h, p) => (p > 0 ? h - p * Math.log2(p) : h), 0));
  return H.reduce((a, b) => a + b, 0) / H.length;
}

function hash(text) {
  let h = 2166136261;
  for (const c of text) h = Math.imul(h ^ c.codePointAt(0), 16777619);
  return h >>> 0;
}

/** Deterministic token vectors: a word embedding plus sinusoidal position encoding. */
export function embed(tokens, dim = 32) {
  return tokens.map((token, pos) => {
    const random = rng(hash(token.toLowerCase()));
    return Array.from({ length: dim }, (_, i) => {
      const angle = pos / 10000 ** ((2 * Math.floor(i / 2)) / dim);
      return gaussian(random) + 0.5 * (i % 2 ? Math.cos(angle) : Math.sin(angle));
    });
  });
}
