/** Grid-world Markov decision process solved by value iteration. */
export const ACTIONS = [[0, -1], [1, 0], [0, 1], [-1, 0]]; // up, right, down, left
export const CELL = { EMPTY: 0, WALL: 1, GOAL: 2, PIT: 3 };

export class GridWorld {
  constructor(width, height, cells = new Array(width * height).fill(CELL.EMPTY)) {
    Object.assign(this, { width, height, cells });
  }

  terminal(s) {
    return this.cells[s] === CELL.GOAL || this.cells[s] === CELL.PIT;
  }

  move(s, [dx, dy]) {
    const x = (s % this.width) + dx;
    const y = Math.floor(s / this.width) + dy;
    if (x < 0 || y < 0 || x >= this.width || y >= this.height) return s;
    const next = y * this.width + x;
    return this.cells[next] === CELL.WALL ? s : next;
  }

  /** Expected return of action a: it slips sideways with probability `slip`. */
  q(V, s, a, { gamma, slip, stepReward }) {
    const outcomes = [[a, 1 - slip], [(a + 1) % 4, slip / 2], [(a + 3) % 4, slip / 2]];
    return outcomes.reduce((total, [dir, p]) => {
      const next = this.move(s, ACTIONS[dir]);
      const bonus = this.cells[next] === CELL.GOAL ? 1 : this.cells[next] === CELL.PIT ? -1 : 0;
      return total + p * (stepReward + bonus + gamma * (this.terminal(next) ? 0 : V[next]));
    }, 0);
  }

  /** One synchronous Bellman optimality backup, with its max-norm residual. */
  sweep(V, options) {
    let residual = 0;
    const next = V.map((v, s) => {
      if (this.terminal(s) || this.cells[s] === CELL.WALL) return 0;
      const best = Math.max(...ACTIONS.map((_, a) => this.q(V, s, a, options)));
      residual = Math.max(residual, Math.abs(best - v));
      return best;
    });
    return { V: next, residual };
  }

  solve(options, tol = 1e-8, maxSweeps = 2000) {
    let V = new Array(this.cells.length).fill(0);
    const residuals = [];
    for (let k = 0; k < maxSweeps; k++) {
      const out = this.sweep(V, options);
      V = out.V;
      residuals.push(out.residual);
      if (out.residual < tol) break;
    }
    const policy = V.map((_, s) => {
      if (this.terminal(s) || this.cells[s] === CELL.WALL) return -1;
      const qs = ACTIONS.map((_, a) => this.q(V, s, a, options));
      return qs.indexOf(Math.max(...qs));
    });
    return { V, policy, residuals };
  }
}
