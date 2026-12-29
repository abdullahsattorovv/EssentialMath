/** Browser inference for the model trained by experiments/digits.py. */
import { softmax } from './attention.js';

export function predict({ w1, b1, w2, b2, temperature }, x) {
  const hidden = b1.map((bias, j) => Math.max(0, x.reduce((s, v, i) => s + v * w1[i][j], bias)));
  const logits = b2.map((bias, k) => hidden.reduce((s, h, j) => s + h * w2[j][k], bias));
  return softmax(logits, temperature);
}

/**
 * Mimics the dataset's preprocessing: a 32x32 binary bitmap is reduced to
 * 8x8 by counting the ink in each 4x4 block, then scaled to [0, 1].
 */
export function downsample(bitmap) {
  const out = new Array(64).fill(0);
  bitmap.forEach((on, i) => {
    if (on) out[Math.floor(i / 128) * 8 + Math.floor((i % 32) / 4)] += 1 / 16;
  });
  return out;
}
