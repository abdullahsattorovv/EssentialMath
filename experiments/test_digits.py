import numpy as np

from digits import init_params, load_splits, loss_and_grad, shift, softmax


def test_gradient_matches_finite_differences():
    rng = np.random.default_rng(0)
    params = init_params(8, rng)
    x, y = rng.random((5, 64)), np.array([0, 1, 2, 3, 4])
    _, grads = loss_and_grad(params, x, y, 1e-3)
    h = 1e-6
    for p, g in zip(params, grads):
        for i in rng.choice(p.size, 5, replace=False):
            keep = p.flat[i]
            p.flat[i] = keep + h
            up = loss_and_grad(params, x, y, 1e-3)[0]
            p.flat[i] = keep - h
            down = loss_and_grad(params, x, y, 1e-3)[0]
            p.flat[i] = keep
            assert abs((up - down) / (2 * h) - g.flat[i]) < 1e-5


def test_splits_do_not_share_images():
    splits = [set(map(bytes, x)) for x, _ in load_splits()]
    assert sum(map(len, splits)) == len(set.union(*splits))


def test_shift_moves_pixels_without_wrapping():
    image = np.zeros((1, 64))
    image[0, 7] = 1  # top-right corner
    assert shift(image, 1, 0).sum() == 0
    assert shift(image, -1, 0)[0, 6] == 1


def test_softmax_is_stable():
    assert np.allclose(softmax(np.array([[1000.0, 1000.0]])), 0.5)
