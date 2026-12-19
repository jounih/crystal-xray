import torch
from crystal_xray.mixed_curvature import mixed_curvature


def test_saddle():
    z = torch.zeros((2, 2), dtype=torch.float64)

    def f(x):
        return x[:, 0] ** 2 - x[:, 1] ** 2

    signs = torch.tensor([[1, 1], [1, -1], [-1, 1], [-1, -1]], dtype=z.dtype)
    assert (f(signs) == 0).all()
    assert (
        mixed_curvature(f, z, h=0.125, probes=4096, chunk=512) - 8
    ).abs().max() < 0.5


def test_multivariate_output():
    z = torch.tensor([[1.0], [2.0]], dtype=torch.float64)
    scores = mixed_curvature(lambda x: torch.cat((x**3, x), 1), z, h=0.125, probes=9)
    torch.testing.assert_close(scores, 18 * z[:, 0] ** 2)
