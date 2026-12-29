import numpy as np

from induction import batch, init, loss_and_grad


def test_backpropagation_matches_finite_differences():
    rng = np.random.default_rng(0)
    p, data = init(0), batch(rng, 4)
    _, grad = loss_and_grad(p, *data)
    for name, w in p.items():
        i = np.unravel_index(np.abs(grad[name]).argmax(), w.shape)
        keep, h = w[i], 1e-5
        w[i] = keep + h
        up = loss_and_grad(p, *data)[0]
        w[i] = keep - h
        down = loss_and_grad(p, *data)[0]
        w[i] = keep
        assert abs((up - down) / (2 * h) - grad[name][i]) < 1e-6, name
