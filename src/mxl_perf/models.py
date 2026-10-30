"""Benchmark model registry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import mxlmodels

if TYPE_CHECKING:
    from collections.abc import Callable

    from mxlpy import Model


@dataclass(frozen=True)
class Bench:
    name: str
    factory: Callable[[], Model]
    t_end: float
    tier: str
    handwritten: bool
    # poolman2000 ships at its steady state (12 steps), so start it away from there.
    y0_scale: float = 1.0
    stiff: bool = True


BENCHES: dict[str, Bench] = {
    b.name: b
    for b in (
        Bench(
            "lotka_volterra",
            mxlmodels.get_lotka_volterra_v1,
            500.0,
            "floor",
            True,
            stiff=False,
        ),
        Bench("zhu2009", mxlmodels.get_zhu_2009, 500.0, "small", True, stiff=False),
        Bench(
            "poolman2000",
            mxlmodels.get_poolman2000,
            500.0,
            "medium",
            True,
            y0_scale=0.5,
        ),
        Bench("matuszynska2019", mxlmodels.get_matuszynska2019, 500.0, "stiff", False),
        Bench("ebeling2026", mxlmodels.get_ebeling_2026, 500.0, "large", False),
    )
}
