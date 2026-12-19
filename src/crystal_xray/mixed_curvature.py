"""Forward-only squared Hessian norm via independent bilinear probes."""

import torch


@torch.no_grad()
def mixed_curvature(fn, x, *, h=0.01, probes=32, seed=0, chunk=8):
    """Per sample, mean over output coordinates of squared Frobenius Hessian norm.

    fn must act deterministically and independently on batch rows. Requires
    a floating point input and output. Finite h has truncation and rounding bias.
    """
    if h <= 0 or probes < 1 or chunk < 1 or not x.is_floating_point():
        raise ValueError("positive h, probes, chunk and floating point input required")
    rng = torch.Generator(device=x.device).manual_seed(seed)
    total = x.new_zeros(
        x.shape[0], dtype=torch.float64 if x.dtype == torch.float64 else torch.float32
    )
    for start in range(0, probes, chunk):
        n = min(chunk, probes - start)
        r, s = (
            torch.randint(2, (n, 2, *x.shape), device=x.device, generator=rng)
            .to(x.dtype)
            .mul_(2)
            .sub_(1)
            .unbind(1)
        )
        v = torch.stack((r + s, r - s, -r + s, -r - s))
        y = fn((x + h * v).flatten(0, 2)).reshape(4, n, len(x), -1).to(total.dtype)
        cross = ((y[0] - y[1]) - (y[2] - y[3])) / (4 * h * h)
        total += cross.square().mean(-1).sum(0)
    return total / probes
