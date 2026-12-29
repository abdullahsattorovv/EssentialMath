/** Word-level n-gram language model with temperature, top-k and top-p sampling. */
export const tokenize = (text) => text.toLowerCase().match(/[\p{L}\p{N}']+|[.,!?;]/gu) ?? [];

/** Next-token counts after the longest suffix of `context` seen in training (backoff). */
export function nextCounts(tokens, context, order = 2) {
  for (let n = Math.min(order, context.length); n >= 0; n--) {
    const suffix = context.slice(context.length - n);
    const counts = new Map();
    for (let i = n; i < tokens.length; i++) {
      if (suffix.every((t, j) => tokens[i - n + j] === t)) counts.set(tokens[i], (counts.get(tokens[i]) ?? 0) + 1);
    }
    if (counts.size) return counts;
  }
  return new Map();
}

/** Temperature, then top-k, then top-p. Returns [token, probability] pairs, most likely first. */
export function distribution(counts, { temperature = 1, topK = Infinity, topP = 1 } = {}) {
  const max = Math.max(...counts.values());
  let items = [...counts].map(([t, c]) => [t, (c / max) ** (1 / temperature)]).sort((a, b) => b[1] - a[1]);
  const normalise = (list) => {
    const sum = list.reduce((s, [, p]) => s + p, 0);
    return list.map(([t, p]) => [t, p / sum]);
  };
  items = normalise(normalise(items).slice(0, topK));
  let mass = 0;
  const cut = items.findIndex(([, p]) => (mass += p) >= topP - 1e-12);
  return normalise(cut < 0 ? items : items.slice(0, cut + 1));
}

export function sample(items, random = Math.random) {
  let r = random();
  for (const [token, p] of items) if ((r -= p) < 0) return token;
  return items.at(-1)?.[0];
}
