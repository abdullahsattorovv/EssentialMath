import { test } from 'node:test';
import assert from 'node:assert/strict';
import { SURFACES, trajectory } from '../src/optim.js';
import { MLP, makeDataset } from '../src/mlp.js';
import { attention, softmax, embed, meanEntropy } from '../src/attention.js';
import { GridWorld, CELL } from '../src/mdp.js';
import { tokenize, nextCounts, distribution, sample } from '../src/lm.js';
import { readFileSync } from 'node:fs';
import { transformer, accuracy } from '../src/induction.js';
import { predict, downsample } from '../src/digits.js';

test('analytic surface gradients match finite differences', () => {
  const h = 1e-6;
  for (const { f, grad } of Object.values(SURFACES)) {
    const [x, y] = [0.7, -0.4];
    const [gx, gy] = grad(x, y);
    assert.ok(Math.abs((f(x + h, y) - f(x - h, y)) / (2 * h) - gx) < 1e-4);
    assert.ok(Math.abs((f(x, y + h) - f(x, y - h)) / (2 * h) - gy) < 1e-4);
  }
});

test('optimizers reduce the loss on the ill-conditioned bowl', () => {
  const s = SURFACES.valley;
  for (const [name, lr] of [['sgd', 0.05], ['momentum', 0.005], ['rmsprop', 0.03], ['adam', 0.1]]) {
    const end = trajectory(s, name, lr, 400).at(-1);
    assert.ok(s.f(...end) < 0.05, `${name} ended at ${s.f(...end)}`);
  }
});

test('gradient descent diverges above the 2/L stability limit', () => {
  const s = SURFACES.valley; // L = 25, so the limit is 0.08
  assert.ok(s.f(...trajectory(s, 'sgd', 0.09, 50).at(-1)) > s.f(...s.start));
});

test('backpropagation passes a gradient check', () => {
  const net = new MLP([2, 5, 4, 1], 3);
  const { train } = makeDataset('moons', 20);
  assert.ok(net.gradientCheck(train.xs, train.ys) < 1e-5);
});

test('network generalises to held-out data', () => {
  for (const kind of ['moons', 'circles', 'xor']) {
    const { train, test: held } = makeDataset(kind);
    const net = new MLP([2, 8, 8, 1], 1);
    const step = net.trainer(0.03);
    for (let i = 0; i < 300; i++) step(train.xs, train.ys);
    assert.ok(net.accuracy(held.xs, held.ys) > 0.9, `${kind}: ${net.accuracy(held.xs, held.ys)}`);
  }
});

test('attention rows are distributions and respect the causal mask', () => {
  const X = embed(['the', 'cat', 'sat', 'down']);
  const { weights } = attention(X, X, X, { causal: true });
  weights.forEach((row, i) => {
    assert.ok(Math.abs(row.reduce((a, b) => a + b) - 1) < 1e-12);
    row.slice(i + 1).forEach((w) => assert.equal(w, 0));
  });
});

test('scaling by sqrt(d) keeps attention from saturating', () => {
  const X = embed(['the', 'cat', 'sat', 'down']);
  assert.ok(meanEntropy(attention(X, X, X).weights)
    > meanEntropy(attention(X, X, X, { scale: false }).weights));
});

test('softmax is stable for large logits', () => {
  assert.deepEqual(softmax([1000, 1000]), [0.5, 0.5]);
});

test('value iteration contracts by at least gamma and finds the goal', () => {
  const world = new GridWorld(5, 4);
  world.cells[4] = CELL.GOAL;
  const gamma = 0.9;
  const { residuals, policy, V } = world.solve({ gamma, slip: 0.2, stepReward: -0.04 });
  for (let k = 1; k < residuals.length; k++) {
    assert.ok(residuals[k] <= gamma * residuals[k - 1] + 1e-12);
  }
  assert.equal(policy[3], 1); // left of the goal: move right
  assert.ok(V[3] > V[15]);
});

test('JavaScript inference matches the NumPy model', () => {
  const load = (name) => JSON.parse(readFileSync(new URL(`../model/${name}.json`, import.meta.url)));
  const model = load('digits');
  const { x, p } = load('parity');
  x.forEach((row, n) => predict(model, row).forEach((v, k) => assert.ok(Math.abs(v - p[n][k]) < 1e-3)));
});

test('downsample counts ink in 4x4 blocks', () => {
  const bitmap = new Array(1024).fill(false);
  for (let y = 0; y < 4; y++) for (let x = 4; x < 8; x++) bitmap[y * 32 + x] = true;
  const out = downsample(bitmap);
  assert.equal(out[1], 1);
  assert.equal(out.reduce((a, b) => a + b), 1);
});

test('n-gram model predicts from context and backs off for unseen words', () => {
  const tokens = tokenize('The cat sat. The cat ran.');
  assert.deepEqual([...nextCounts(tokens, ['the', 'cat']).keys()], ['sat', 'ran']);
  assert.ok(nextCounts(tokens, ['zebra']).size > 1);
});

test('temperature, top-k and top-p reshape the distribution', () => {
  const counts = new Map([['a', 6], ['b', 3], ['c', 1]]);
  assert.ok(distribution(counts, { temperature: 0.1 })[0][1] > 0.99);
  assert.equal(distribution(counts, { topK: 2 }).length, 2);
  assert.equal(distribution(counts, { topP: 0.5 }).length, 1);
  assert.equal(sample(distribution(counts), () => 0.95), 'c');
});

test('JavaScript transformer matches NumPy and depends on head 0.0', () => {
  const load = (name) => JSON.parse(readFileSync(new URL(`../model/${name}.json`, import.meta.url)));
  const model = load('induction');
  const { tokens, logits } = load('induction_parity');
  tokens.forEach((row, n) => transformer(model, row).logits.forEach((l, i) =>
    l.forEach((v, k) => assert.ok(Math.abs(v - logits[n][i][k]) < 1e-6))));
  assert.ok(accuracy(model, new Set()) > 0.98);
  assert.ok(accuracy(model, new Set(['0.0'])) < 0.5);
});
