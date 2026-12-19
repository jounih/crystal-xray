from itertools import product, permutations

import numpy as np
from crystal_xray import ising_box_gl2_invariants, ising_box_sensor_flux


def table(J, fields=(0.0,) * 4):
    x = np.array(list(product((1, -1), repeat=4)))
    w = np.exp((x * np.roll(x, -1, axis=1)) @ J + x @ fields)
    return (w / w.sum()).reshape((2,) * 4)


def test_scrambled():
    rng = np.random.default_rng(1559)
    for signs in product((-1, 1), repeat=4):
        for p in permutations(range(4)):
            T = table(signs * rng.uniform(0.15, 0.8, 4), rng.uniform(-0.8, 0.8, 4))
            mat = []
            for _ in range(4):
                s = rng.uniform(0.06, 0.3)
                t = rng.uniform(0.7, 0.94)
                mat.append(np.array([[s, t], [1 - s, 1 - t]])[:: rng.choice((-1, 1))])
            T = np.einsum("ai,bj,ck,dl,ijkl->abcd", *mat, T).transpose(p)
            out = ising_box_sensor_flux(T)
            assert out["flux"] == np.prod(signs), (p, out)
            a, b, c, d = out["order"]
            assert abs(p[a] - p[c]) == abs(p[b] - p[d]) == 2


def test_collision_and_degeneracy():
    a = np.arcsinh(1.0) / 2
    b = (np.arccosh(7) + np.arccosh(5)) / 4
    d = (np.arccosh(7) - np.arccosh(5)) / 4
    for j, truth in [([a] * 4, 1), ([a, b, a, -d], -1)]:
        P = table(j)
        inv = ising_box_gl2_invariants(P)
        assert np.isclose(inv["coupling_contrast_R1"], 1)
        assert np.isclose(inv["frustration_invariant_R2"], 4)
        assert ising_box_sensor_flux(P)["flux"] == truth
    for p in permutations(range(4)):
        out = ising_box_sensor_flux(table([a, a, a, -a]).transpose(p))
        assert out["flux"] == -1 and out["order"] is None
    assert ising_box_sensor_flux(np.ones((2,) * 4))["flux"] is None
