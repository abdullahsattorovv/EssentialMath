/** Test surfaces with analytic gradients, and first-order optimizers. */
export const SURFACES = {
  valley: {
    label: 'Ill-conditioned bowl',
    f: (x, y) => 0.5 * (x * x + 25 * y * y),
    grad: (x, y) => [x, 25 * y],
    domain: [-4, 4, -2.5, 2.5], start: [-3.5, 1.8], min: [[0, 0]],
  },
  rosenbrock: {
    label: 'Rosenbrock',
    f: (x, y) => (1 - x) ** 2 + 100 * (y - x * x) ** 2,
    grad: (x, y) => [-2 * (1 - x) - 400 * x * (y - x * x), 200 * (y - x * x)],
    domain: [-2, 2, -1, 3], start: [-1.5, 2.2], min: [[1, 1]],
  },
  himmelblau: {
    label: 'Himmelblau (four minima)',
    f: (x, y) => (x * x + y - 11) ** 2 + (x + y * y - 7) ** 2,
    grad: (x, y) => [
      4 * x * (x * x + y - 11) + 2 * (x + y * y - 7),
      2 * (x * x + y - 11) + 4 * y * (x + y * y - 7),
    ],
    domain: [-5, 5, -5, 5], start: [-0.3, -0.9],
    min: [[3, 2], [-2.805, 3.131], [-3.779, -3.283], [3.584, -1.848]],
  },
};

/** Each factory returns step(params, grads), updating params in place. */
export const OPTIMIZERS = {
  sgd: (lr) => (p, g) => g.forEach((gi, i) => { p[i] -= lr * gi; }),
  momentum: (lr, beta = 0.9) => {
    const v = [];
    return (p, g) => g.forEach((gi, i) => {
      v[i] = beta * (v[i] ?? 0) + gi;
      p[i] -= lr * v[i];
    });
  },
  rmsprop: (lr, rho = 0.9, eps = 1e-8) => {
    const s = [];
    return (p, g) => g.forEach((gi, i) => {
      s[i] = rho * (s[i] ?? 0) + (1 - rho) * gi * gi;
      p[i] -= (lr * gi) / (Math.sqrt(s[i]) + eps);
    });
  },
  adam: (lr, b1 = 0.9, b2 = 0.999, eps = 1e-8) => {
    const m = [];
    const v = [];
    let t = 0;
    return (p, g) => {
      t += 1;
      g.forEach((gi, i) => {
        m[i] = b1 * (m[i] ?? 0) + (1 - b1) * gi;
        v[i] = b2 * (v[i] ?? 0) + (1 - b2) * gi * gi;
        const mHat = m[i] / (1 - b1 ** t);
        const vHat = v[i] / (1 - b2 ** t);
        p[i] -= (lr * mHat) / (Math.sqrt(vHat) + eps);
      });
    };
  },
};

/** Runs an optimizer and returns the visited points. Stops early on divergence. */
export function trajectory(surface, name, lr, steps, start = surface.start) {
  const step = OPTIMIZERS[name](lr);
  const p = [...start];
  const path = [[...p]];
  for (let k = 0; k < steps; k++) {
    step(p, surface.grad(p[0], p[1]));
    if (!p.every(Number.isFinite) || Math.hypot(p[0], p[1]) > 1e6) break;
    path.push([...p]);
  }
  return path;
}
