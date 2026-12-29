"""Handwritten-digit study: baselines, a NumPy MLP, calibration and error analysis.

Protocol: one stratified 60/20/20 split. Every choice (regularisation, width,
augmentation, temperature) is made on validation data. The test set is only
used to report the chosen models.

Run from the repository root:  python experiments/digits.py
"""
import json
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

OUT = Path(__file__).resolve().parent.parent / "model"
SEEDS = range(5)


def load_splits(seed=0):
    data = load_digits()
    x, y = data.data / 16.0, data.target
    x_train, x_rest, y_train, y_rest = train_test_split(
        x, y, test_size=0.4, stratify=y, random_state=seed)
    x_val, x_test, y_val, y_test = train_test_split(
        x_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=seed)
    return (x_train, y_train), (x_val, y_val), (x_test, y_test)


def shift(x, dx, dy):
    """Translate flattened 8x8 images, filling the border with zeros."""
    images = x.reshape(-1, 8, 8)
    out = np.zeros_like(images)
    out[:, max(dy, 0):8 + min(dy, 0), max(dx, 0):8 + min(dx, 0)] = \
        images[:, max(-dy, 0):8 + min(-dy, 0), max(-dx, 0):8 + min(-dx, 0)]
    return out.reshape(len(x), 64)


def augment(x, y):
    """Add the four one-pixel translations of every training image."""
    moves = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]
    return np.concatenate([shift(x, *m) for m in moves]), np.tile(y, len(moves))


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=1, keepdims=True)


def forward(params, x):
    w1, b1, w2, b2 = params
    hidden = np.maximum(x @ w1 + b1, 0)
    return hidden, hidden @ w2 + b2


def loss_and_grad(params, x, y, decay):
    w1, _, w2, _ = params
    hidden, logits = forward(params, x)
    p = softmax(logits)
    n = len(y)
    loss = -np.log(p[np.arange(n), y] + 1e-12).mean() + 0.5 * decay * ((w1**2).sum() + (w2**2).sum())
    d_logits = p
    d_logits[np.arange(n), y] -= 1
    d_logits /= n
    d_hidden = (d_logits @ w2.T) * (hidden > 0)
    return loss, [x.T @ d_hidden + decay * w1, d_hidden.sum(0),
                  hidden.T @ d_logits + decay * w2, d_logits.sum(0)]


def init_params(width, rng):
    return [rng.normal(0, np.sqrt(2 / 64), (64, width)), np.zeros(width),
            rng.normal(0, np.sqrt(2 / width), (width, 10)), np.zeros(10)]


def train_mlp(x, y, x_val, y_val, width, decay, seed, epochs=60, batch=64, lr=3e-3):
    """Mini-batch Adam, keeping the epoch with the lowest validation loss."""
    rng = np.random.default_rng(seed)
    params = init_params(width, rng)
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    best, best_loss, t = None, np.inf, 0
    for _ in range(epochs):
        order = rng.permutation(len(x))
        for start in range(0, len(x), batch):
            idx = order[start:start + batch]
            _, grads = loss_and_grad(params, x[idx], y[idx], decay)
            t += 1
            for i, g in enumerate(grads):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                params[i] -= lr * (m[i] / (1 - 0.9**t)) / (np.sqrt(v[i] / (1 - 0.999**t)) + 1e-8)
        val_loss = nll(forward(params, x_val)[1], y_val)
        if val_loss < best_loss:
            best, best_loss = [p.copy() for p in params], val_loss
    return best, best_loss


def nll(logits, y, temperature=1.0):
    p = softmax(logits / temperature)
    return float(-np.log(p[np.arange(len(y)), y] + 1e-12).mean())


def ece(p, y, bins=10):
    """Expected calibration error over equal-width confidence bins."""
    conf, correct = p.max(1), p.argmax(1) == y
    which = np.minimum((conf * bins).astype(int), bins - 1)
    return float(sum(abs(correct[which == b].mean() - conf[which == b].mean()) * (which == b).mean()
                     for b in range(bins) if (which == b).any()))


def bootstrap_ci(correct, rounds=5000, seed=0):
    rng = np.random.default_rng(seed)
    means = rng.choice(correct, (rounds, len(correct))).mean(axis=1)
    return [float(q) for q in np.quantile(means, [0.025, 0.975])]


def accuracy(params, x, y):
    return float((forward(params, x)[1].argmax(1) == y).mean())


def shifted_accuracy(predict, x, y):
    return float(np.mean([(predict(shift(x, *m)) == y).mean()
                          for m in [(1, 0), (-1, 0), (0, 1), (0, -1)]]))


def main():
    (x_tr, y_tr), (x_val, y_val), (x_te, y_te) = load_splits()

    majority = float((y_te == np.bincount(y_tr).argmax()).mean())

    logreg = max((LogisticRegression(C=c, max_iter=5000).fit(x_tr, y_tr) for c in [0.1, 1, 10, 100]),
                 key=lambda model: model.score(x_val, y_val))

    variants = {}
    for name, (x_fit, y_fit) in {"mlp": (x_tr, y_tr), "mlp_augmented": augment(x_tr, y_tr)}.items():
        # Grid search on validation loss with one seed, then repeat over seeds.
        grid = [(w, d) for w in (32, 64) for d in (0.0, 1e-4, 1e-3)]
        width, decay = min(grid, key=lambda g: train_mlp(x_fit, y_fit, x_val, y_val, *g, seed=0)[1])
        runs = [train_mlp(x_fit, y_fit, x_val, y_val, width, decay, s) for s in SEEDS]
        variants[name] = {"width": width, "decay": decay, "runs": runs}

    def summarise(v):
        clean = [accuracy(p, x_te, y_te) for p, _ in v["runs"]]
        moved = [shifted_accuracy(lambda z, p=p: forward(p, z)[1].argmax(1), x_te, y_te) for p, _ in v["runs"]]
        return {"test_mean": float(np.mean(clean)), "test_std": float(np.std(clean)),
                "shifted_mean": float(np.mean(moved)), "width": v["width"], "weight_decay": v["decay"]}

    table = {
        "majority": {"test_mean": majority, "test_std": 0.0, "shifted_mean": majority},
        "logistic_regression": {
            "test_mean": float(logreg.score(x_te, y_te)), "test_std": 0.0,
            "shifted_mean": shifted_accuracy(logreg.predict, x_te, y_te)},
        **{name: summarise(v) for name, v in variants.items()},
    }

    # Ship the augmented model (robust to translation, which hand drawing needs),
    # picking the seed by validation loss, never by test accuracy.
    params, _ = min(variants["mlp_augmented"]["runs"], key=lambda r: r[1])
    val_logits, test_logits = forward(params, x_val)[1], forward(params, x_te)[1]
    temps = np.linspace(0.5, 5, 451)
    temperature = float(min(temps, key=lambda t: nll(val_logits, y_val, t)))
    before, after = softmax(test_logits), softmax(test_logits / temperature)
    pred = after.argmax(1)

    confusion = np.zeros((10, 10), int)
    np.add.at(confusion, (y_te, pred), 1)
    off = confusion * (1 - np.eye(10, dtype=int))
    pairs = sorted(((int(off[i, j]), i, j) for i in range(10) for j in range(10) if off[i, j]), reverse=True)

    noise_rng = np.random.default_rng(0)
    noise = {str(s): float((forward(params, np.clip(x_te + noise_rng.normal(0, s, x_te.shape), 0, 1))[1]
                            .argmax(1) == y_te).mean()) for s in (0.1, 0.2, 0.3)}

    results = {
        "split": {"train": len(y_tr), "validation": len(y_val), "test": len(y_te)},
        "models": table,
        "shipped": {
            "test_accuracy": float((pred == y_te).mean()),
            "ci95": bootstrap_ci((pred == y_te).astype(float)),
            "temperature": temperature,
            "ece_before": ece(before, y_te), "ece_after": ece(after, y_te),
            "noise_accuracy": noise,
            "confusions": [{"true": i, "predicted": j, "count": c} for c, i, j in pairs[:5]],
        },
    }

    OUT.mkdir(exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    w1, b1, w2, b2 = (np.round(p, 6).tolist() for p in params)
    (OUT / "digits.json").write_text(json.dumps(
        {"w1": w1, "b1": b1, "w2": w2, "b2": b2, "temperature": temperature}))
    # Reference predictions so the JavaScript port can be tested for parity.
    (OUT / "parity.json").write_text(json.dumps(
        {"x": x_te[:20].tolist(), "p": np.round(after[:20], 6).tolist()}))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
