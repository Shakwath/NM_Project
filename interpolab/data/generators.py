"""Node generators and function-based datasets."""
from __future__ import annotations

import numpy as np

from .dataset import Dataset
from .parser import compile_expression

NODE_KINDS = ("uniform", "random", "clustered", "chebyshev")
MAX_NODES = 500


def chebyshev_nodes(a, b, n):
    k = np.arange(n)
    return np.sort((a + b) / 2 + (b - a) / 2 * np.cos((2 * k + 1) * np.pi / (2 * n)))


def make_nodes(kind, a, b, n, seed=0):
    """uniform | random (jittered, irregular) | clustered (two clusters, big gap) | chebyshev."""
    if n < 2:
        raise ValueError("need at least 2 nodes")
    if kind == "uniform":
        return np.linspace(a, b, n)
    if kind == "chebyshev":
        return chebyshev_nodes(a, b, n)
    if kind == "random":
        rng = np.random.default_rng(seed)
        x = np.linspace(a, b, n)
        x[1:-1] += rng.uniform(-0.35, 0.35, n - 2) * (b - a) / (n - 1)
        return x
    if kind == "clustered":
        if n < 4:
            raise ValueError("clustered nodes need n >= 4")
        k1 = n // 2
        L = b - a
        return np.concatenate([np.linspace(a, a + 0.3 * L, k1), np.linspace(b - 0.3 * L, b, n - k1)])
    raise ValueError(f"unknown node kind '{kind}' (choose from {NODE_KINDS})")


def dataset_from_function(expr, a, b, n, kind="uniform", seed=0, noise_sd=0.0, name=None):
    """Sample f(x) at generated nodes. Non-finite samples are removed and logged;
    optional Gaussian noise (seeded) is added to y; the noise-free f stays the reference."""
    if not (np.isfinite(a) and np.isfinite(b) and a < b):
        raise ValueError("need finite a < b")
    if not (2 <= n <= MAX_NODES):
        raise ValueError(f"n must be between 2 and {MAX_NODES}")
    f = compile_expression(expr)
    x = make_nodes(kind, a, b, n, seed)
    y = f(x)
    ds = Dataset(name=name or f"f(x) = {expr}", reference_expr=expr)
    ds.log.append(f"generated {n} {kind} nodes on [{a:g}, {b:g}] from f(x) = {expr}")
    good = np.isfinite(y)
    if not good.all():
        bad = x[~good]
        ds.log.append(f"f(x) not finite at {bad.size} node(s) (e.g. x = {bad[0]:g}): removed, not imputed")
    y_out = y[good].copy()
    if noise_sd > 0:
        y_out = y_out + np.random.default_rng(seed).normal(0.0, noise_sd, y_out.size)
        ds.log.append(f"added Gaussian noise, sd = {noise_sd:g}, seed = {seed}")
    for xi, yi in zip(x[good], y_out):
        ds.add_point(xi, yi, log=False)
    return ds
