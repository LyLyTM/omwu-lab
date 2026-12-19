"""omwu-lab: best-iterate convergence of OMWU vs dimension (arXiv:2612.26146)."""

from .core import (
    adversary_search,
    bernoulli_kl,
    core2,
    cyclic_game,
    duality_gap,
    equilibria,
    fit_loglog_slope,
    game_value_bounds,
    project_simplex,
    random_game,
    relay_exponent,
    run_dynamics,
    softmax_from_log,
    witness3,
    witness_horizon,
)

__version__ = "0.1.0"

__all__ = [
    "adversary_search",
    "bernoulli_kl",
    "core2",
    "cyclic_game",
    "duality_gap",
    "equilibria",
    "fit_loglog_slope",
    "game_value_bounds",
    "project_simplex",
    "random_game",
    "relay_exponent",
    "run_dynamics",
    "softmax_from_log",
    "witness3",
    "witness_horizon",
]
