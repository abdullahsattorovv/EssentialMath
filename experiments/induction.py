"""Do induction heads emerge in a tiny attention-only transformer?

Two layers, two heads each, hand-written backpropagation in NumPy. Every sequence repeats a
block of distinct random tokens. The block length varies, so a fixed positional offset cannot
solve the task: the model has to find the earlier copy of the current token.
"""
import json
from pathlib import Path

import numpy as np

V, T, D, H, L = 20, 18, 32, 2, 2
DH = D // H
ROOT = Path(__file__).resolve().parents[1]


def batch(rng, n):
    period = rng.integers(5, 10, n)
    blocks = rng.random((n, V)).argsort(1)  # distinct tokens per row
    seq = blocks[np.arange(n)[:, None], np.arange(T + 1) % period[:, None]]
    mask = np.arange(1, T + 1) >= period[:, None]  # targets that were seen before
    return seq[:, :-1], seq[:, 1:], mask


def init(seed):
    rng = np.random.default_rng(seed)
    shapes = {"E": (V, D), "P": (T, D), "U": (D, V)}
    shapes |= {f"{m}{l}": (D, D) for l in range(L) for m in "QKVO"}
    return {k: rng.normal(0, 0.1, s) for k, s in shapes.items()}


def split(x):
    return x.reshape(*x.shape[:2], H, DH).transpose(0, 2, 1, 3)


def merge(x):
    return x.transpose(0, 2, 1, 3).reshape(x.shape[0], x.shape[2], D)


def forward(p, tok, ablate=()):
    x = p["E"][tok] + p["P"][: tok.shape[1]]
    causal = np.triu(np.ones((tok.shape[1],) * 2, bool), 1)
    cache, attn = [], []
    for l in range(L):
        q, k, v = (split(x @ p[f"{m}{l}"]) for m in "QKV")
        s = np.where(causal, -1e9, q @ k.swapaxes(-1, -2) / DH**0.5)
        a = np.exp(s - s.max(-1, keepdims=True))
        a /= a.sum(-1, keepdims=True)
        o = a @ v
        for layer, head in ablate:
            if layer == l:
                o[:, head] = 0
        o = merge(o)
        cache.append((x, q, k, v, a, o))
        attn.append(a)
        x = x + o @ p[f"O{l}"]
    return x @ p["U"], x, cache, attn


def loss_and_grad(p, tok, target, mask):
    logits, x, cache, _ = forward(p, tok)
    z = logits - logits.max(-1, keepdims=True)
    prob = np.exp(z) / np.exp(z).sum(-1, keepdims=True)
    picked = np.take_along_axis(prob, target[..., None], -1)[..., 0]
    loss = -(np.log(picked + 1e-12) * mask).sum() / mask.sum()
    d = prob.copy()
    np.put_along_axis(d, target[..., None], picked[..., None] - 1, -1)
    d *= mask[..., None] / mask.sum()
    g = {"U": x.reshape(-1, D).T @ d.reshape(-1, V)}
    dx = d @ p["U"].T
    outer = lambda a, b: a.reshape(-1, D).T @ b.reshape(-1, D)
    for l in reversed(range(L)):
        xin, q, k, v, a, o = cache[l]
        g[f"O{l}"] = outer(o, dx)
        do = split(dx @ p[f"O{l}"].T)
        dv = a.swapaxes(-1, -2) @ do
        da = do @ v.swapaxes(-1, -2)
        ds = a * (da - (da * a).sum(-1, keepdims=True)) / DH**0.5
        dq, dk = merge(ds @ k), merge(ds.swapaxes(-1, -2) @ q)
        dv = merge(dv)
        for m, grad in zip("QKV", (dq, dk, dv)):
            g[f"{m}{l}"] = outer(xin, grad)
            dx = dx + grad @ p[f"{m}{l}"].T
    g["P"] = np.zeros_like(p["P"])
    g["P"][: tok.shape[1]] = dx.sum(0)
    g["E"] = np.zeros_like(p["E"])
    np.add.at(g["E"], tok, dx)
    return loss, g


def train(seed, steps=8000, lr=3e-3):
    p, rng = init(seed), np.random.default_rng(seed + 100)
    m = {k: np.zeros_like(w) for k, w in p.items()}
    v = {k: np.zeros_like(w) for k, w in p.items()}
    for t in range(1, steps + 1):
        _, g = loss_and_grad(p, *batch(rng, 64))
        rate = lr * min(1, 2 * (1 - t / steps) + 0.05)
        for k in p:
            m[k] = 0.9 * m[k] + 0.1 * g[k]
            v[k] = 0.99 * v[k] + 0.01 * g[k] ** 2
            p[k] -= rate * (m[k] / (1 - 0.9**t)) / (np.sqrt(v[k] / (1 - 0.99**t)) + 1e-8)
    return p


def evaluate(p, ablate=()):
    tok, target, mask = batch(np.random.default_rng(999), 2000)
    logits, _, _, attn = forward(p, tok, ablate)
    accuracy = float((logits.argmax(-1) == target)[mask].mean())
    # Attention mass on the previous token, and on the token after an earlier copy.
    i = np.arange(T)
    previous = i[None, :] == i[:, None] - 1
    induction = np.zeros((len(tok), T, T), bool)
    induction[:, :, 1:] = tok[:, :, None] == tok[:, None, :-1]
    induction &= np.tri(T, dtype=bool)
    scores = {
        f"{l}.{h}": {
            "previous_token": float((attn[l][:, h] * previous).sum(-1)[:, 1:].mean()),
            "induction": float((attn[l][:, h] * induction).sum(-1)[mask].mean()),
        }
        for l in range(L) for h in range(H)
    }
    return accuracy, scores


def main():
    runs, models = [], []
    for seed in range(3):
        p = train(seed)
        accuracy, scores = evaluate(p)
        ablated = {f"{l}.{h}": evaluate(p, [(l, h)])[0] for l in range(L) for h in range(H)}
        ablated["1.0+1.1"] = evaluate(p, [(1, 0), (1, 1)])[0]
        runs.append({"seed": seed, "accuracy": accuracy, "ablated": ablated, "scores": scores})
        models.append(p)
        print(json.dumps(runs[-1]))
    # Ship seed 0: fixed in advance, not chosen for the best picture.
    p = models[0]
    out = ROOT / "model"
    weights = {k: np.round(w, 5).tolist() for k, w in p.items()}
    (out / "induction.json").write_text(json.dumps(weights, separators=(",", ":")))
    rounded = {k: np.array(w) for k, w in weights.items()}
    tok = batch(np.random.default_rng(5), 3)[0]
    parity = {"tokens": tok.tolist(), "logits": forward(rounded, tok)[0].tolist()}
    (out / "induction_parity.json").write_text(json.dumps(parity, separators=(",", ":")))
    (out / "induction_results.json").write_text(json.dumps({"chance": 1 / V, "runs": runs}, indent=1))


if __name__ == "__main__":
    main()
