"""Episode budget of the generation-based engines (M1, M2 cmawm, M4-CatCMA). Added 2026-12-08.

Every generation evaluates `n_rows` networks (lambda offspring + the center, + the re-evaluated elites of
paired SLR-ES) on the SAME K episode seeds. When the budget left cannot pay a full generation, the last
generation uses fewer episodes per network, K' = (budget - used) // n_rows, so a run uses its budget to
within n_rows - 1 episodes instead of overshooting it by up to a whole generation. lambda never changes
(the libraries' update needs a full population); only the last ranking is noisier.
"""
from __future__ import annotations


def episodes_this_gen(budget: int | None, used: int, n_rows: int, k: int) -> int:
    """Episodes per network for the next generation (k, or fewer at the end); 0 = no generation fits."""
    if not budget:
        return k
    return max(0, min(k, (budget - used) // n_rows))


def budget_exhausted(budget: int | None, used: int, n_rows: int) -> bool:
    """True when another generation of n_rows networks could not get even one episode each."""
    return bool(budget) and budget - used < n_rows
