"""Time one (backend, size) case against whatever MxlPy version is installed.

Runs inside a per-version env (`build/envs/<v>/bin/python -I worker.py ...`), so it
must not import mxl_perf: only the stdlib, numpy and the mxlpy under test.
Prints one JSON row per requested step on stdout.

The model is built only with the API that has been stable since v0.1:
`Model().add_variables/add_parameters/add_reaction(name, fn, args=, stoichiometry=)`.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import importlib.util
import json
import resource
import statistics
import sys
import time
import traceback
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

STEPS = ("build", "setup", "warm", "extract")
MODEL = "model"  # pseudo-backend: the backend-independent build step only
DEFAULT = "default"  # whatever DefaultIntegrator is in this version's env
BACKENDS = (DEFAULT, "scipy", "diffrax", "native-llvm", "native-wasm", "sundials")
SIZES = (10, 100, 1000)
T_END = 100.0
STEPS_OUT = 200
ERR_FLOOR = 1e-6
DEPS = (
    "mxlpy", "numpy", "scipy", "pandas", "sympy", "jax", "diffrax",
    "mxlpy-native", "llvmlite", "wasmtime", "sundials4py",
)  # fmt: skip


# Rate functions: module level and arithmetic only, so Native can lower them.
def constant(k: float) -> float:
    return k


def mass_action(s: float, k: float) -> float:
    return k * s


def reversible_mass_action(s: float, p: float, kf: float, kr: float) -> float:
    return kf * s - kr * p


def michaelis_menten(s: float, vmax: float, km: float) -> float:
    return vmax * s / (km + s)


@dataclasses.dataclass(frozen=True)
class Chain:
    """influx -> x1 <-> x2 -MM-> x3 <-> ... -> xN -> out.

    Step i (x_i -> x_{i+1}) is reversible mass action for odd i, MM for even i.
    Rate constants are log-spaced over 1e-1..1e2 in a seeded random order.
    """

    n: int
    k_in: float
    k_out: float
    k: np.ndarray  # forward constant / vmax offset per inner step, length n-1
    kind: tuple[str, ...]  # "ma" | "mm" per inner step

    @property
    def y0(self) -> np.ndarray:
        return np.zeros(self.n)


def chain(n: int) -> Chain:
    rng = np.random.default_rng(0)
    k = rng.permutation(np.logspace(-1, 2, n - 1))
    kind = tuple("ma" if i % 2 == 1 else "mm" for i in range(1, n))
    return Chain(n=n, k_in=1.0, k_out=1.0, k=k, kind=kind)


def chain_parameters(c: Chain) -> dict[str, float]:
    pars = {"k_in": c.k_in, "k_out": c.k_out}
    for i, (k, kind) in enumerate(zip(c.k, c.kind, strict=True), 1):
        if kind == "ma":
            pars[f"kf{i}"] = float(k)
            pars[f"kr{i}"] = float(k) * 0.1
        else:
            # vmax above the influx so nothing accumulates without bound
            pars[f"vmax{i}"] = 2.0 + float(k)
            pars[f"km{i}"] = 1.0
    return pars


def build_model(c: Chain) -> Any:
    from mxlpy import Model

    m = Model()
    m.add_variables({f"x{i}": 0.0 for i in range(1, c.n + 1)})
    m.add_parameters(chain_parameters(c))
    m.add_reaction("v0", constant, args=["k_in"], stoichiometry={"x1": 1})
    for i, kind in enumerate(c.kind, 1):
        s, p = f"x{i}", f"x{i + 1}"
        if kind == "ma":
            fn, args = reversible_mass_action, [s, p, f"kf{i}", f"kr{i}"]
        else:
            fn, args = michaelis_menten, [s, f"vmax{i}", f"km{i}"]
        m.add_reaction(f"v{i}", fn, args=args, stoichiometry={s: -1, p: 1})
    m.add_reaction(
        f"v{c.n}", mass_action, args=[f"x{c.n}", "k_out"], stoichiometry={f"x{c.n}": -1}
    )
    return m


# Version adapters ------------------------------------------------------------


class Unavailable(Exception):  # noqa: N818
    pass


def integrator_class(backend: str) -> type:
    import mxlpy.integrators as ints

    name = {
        DEFAULT: "DefaultIntegrator",
        "scipy": "Scipy",
        "diffrax": "Diffrax",
        "sundials": "Sundials",
    }.get(backend, "Native")
    try:
        cls = getattr(ints, name)
    except (AttributeError, ImportError) as e:
        msg = f"mxlpy.integrators.{name}: {e}"
        raise Unavailable(msg) from e
    if backend.startswith("native-"):
        mod = "mxlpy_native" if backend == "native-llvm" else "wasmtime"
        if importlib.util.find_spec(mod) is None:
            msg = f"{backend} needs {mod}"
            raise Unavailable(msg)
    return cls


def integrator_factory(
    backend: str, rtol: float, atol: float
) -> tuple[Any, dict[str, Any], list[str]]:
    """Bind explicit settings where this version's integrator accepts them."""
    cls = integrator_class(backend)
    fields = (
        {f.name for f in dataclasses.fields(cls)}
        if dataclasses.is_dataclass(cls)
        else set()
    )
    wanted: dict[str, Any] = {"rtol": rtol, "atol": atol}
    if backend == "scipy":
        wanted["method"] = "LSODA"
    elif backend == "sundials":
        wanted["method"] = "BDF"
    elif backend.startswith("native-"):
        wanted["method"] = "Radau"
        wanted["backend"] = backend.removeprefix("native-")
    kw: dict[str, Any] = {}
    ignored: list[str] = []
    if backend == "diffrax" and "stepsize_controller" in fields:
        from diffrax import PIDController

        kw["stepsize_controller"] = PIDController(rtol=rtol, atol=atol)
        wanted = {}
    for key, value in wanted.items():
        if key in fields:
            kw[key] = value
        elif key == "backend":
            msg = f"{cls.__name__} has no backend selection"
            raise Unavailable(msg)
        else:
            ignored.append(key)
    return functools.partial(cls, **kw), kw, ignored


def make_simulator(model: Any, factory: Any) -> Any:
    from mxlpy import Simulator

    return Simulator(model, integrator=factory)


def integrator_name(sim: Any) -> str:
    """Class doing the work, e.g. "Auto (Native)" where Auto picked Native."""
    outer = sim.integrator
    name = type(outer).__name__
    inner = getattr(outer, "integrator", None)
    return name if inner is None else f"{name} ({type(inner).__name__})"


def simulate(sim: Any) -> None:
    sim.simulate(T_END, steps=STEPS_OUT)


def result(sim: Any) -> Any:
    """Simulation result across the get_result() variants (None / Result[T])."""
    res = sim.get_result()
    if res is None:
        msg = "simulation produced no result"
        raise RuntimeError(msg)
    if hasattr(res, "unwrap_or_err"):
        res = res.unwrap_or_err()
    return res


def extract(sim: Any) -> tuple[Any, Any]:
    res = result(sim)
    return res.get_variables(), res.get_fluxes()


def final_state(sim: Any, n: int) -> np.ndarray:
    variables, _ = extract(sim)
    return variables[[f"x{i}" for i in range(1, n + 1)]].to_numpy()[-1]


# Timing ------------------------------------------------------------------------


def timed(fn: Any) -> float:
    t0 = time.perf_counter()
    fn()
    return time.perf_counter() - t0


def sample(fn: Any, samples: int, budget: float) -> list[float]:
    out: list[float] = []
    started = time.perf_counter()
    for i in range(samples):
        # fast runs reach `samples`; a run slower than the whole budget stops at 1
        if i >= 1 and time.perf_counter() - started > budget:
            break
        out.append(fn())
    return out


def summary(samples: list[float]) -> dict[str, Any]:
    q = statistics.quantiles(samples, n=4) if len(samples) > 1 else [samples[0]] * 3
    return {
        "median_s": statistics.median(samples),
        "iqr_s": q[2] - q[0],
        "repeats": len(samples),
        "samples_s": samples,
    }


def deps() -> dict[str, str]:
    out = {}
    for d in DEPS:
        try:
            out[d] = metadata.version(d)
        except metadata.PackageNotFoundError:
            continue
    return out


def run(args: argparse.Namespace, rows: dict[str, dict[str, Any]]) -> None:
    """Fill `rows` step by step, so steps finished before a crash are kept."""
    steps = args.steps.split(",")
    c = chain(args.n)
    ref = np.array(json.loads(args.ref.read_text())) if args.ref else None

    def done(step: str, **kw: Any) -> None:
        if step in steps:
            rows[step] = {"step": step} | kw

    # build: model construction alone, repeated (it is cheap and noisy); the first
    # call pays mxlpy's lazy imports, so it is not a sample
    build_model(c)
    build = sample(lambda: timed(lambda: build_model(c)), args.samples, args.budget)
    done("build", status="ok", **summary(build))
    if args.backend == MODEL:
        return
    model = build_model(c)

    try:
        factory, settings, ignored = integrator_factory(
            args.backend, args.rtol, args.atol
        )
    except Unavailable as e:
        for s in STEPS[1:]:
            done(s, status="unavailable", message=str(e))
        return
    common = {"settings": settings, "ignored_kwargs": ignored}

    # setup: Simulator construction plus the first run (compile/JIT included)
    # An ImportError here is a missing optional backend, not a regression.
    try:
        t0 = time.perf_counter()
        sim = make_simulator(model, factory)
        t_init = time.perf_counter() - t0
        t_first = timed(lambda: simulate(sim))
    except ImportError as e:
        for s in STEPS[1:]:
            done(s, status="unavailable", message=f"{type(e).__name__}: {e}")
        return
    y_end = final_state(sim, c.n)
    err = (
        float(np.max(np.abs(y_end - ref) / (np.abs(ref) + ERR_FLOOR)))
        if ref is not None
        else None
    )
    common["err"] = err
    common["integrator"] = integrator_name(sim)
    done("setup", status="ok", median_s=t_init + t_first, init_s=t_init,
         first_run_s=t_first, repeats=1, **common)  # fmt: skip

    # warm: clear_results() rebuilds the integrator from y0 (compiles are cached)
    def warm_once() -> float:
        sim.clear_results()
        return timed(lambda: simulate(sim))

    if "warm" in steps:
        warm_once()
        done("warm", status="ok", **summary(sample(warm_once, args.samples, args.budget)),
             **common)  # fmt: skip

    # extract: get_result() to dataframes on a fresh simulation each time
    def extract_once() -> float:
        sim.clear_results()
        simulate(sim)
        return timed(lambda: extract(sim))

    if "extract" in steps:
        done("extract", status="ok",
             **summary(sample(extract_once, args.samples, args.budget)), **common)  # fmt: skip


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=(MODEL, *BACKENDS), required=True)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--steps", default=",".join(STEPS))
    p.add_argument("--rtol", type=float, default=1e-6)
    p.add_argument("--atol", type=float, default=1e-6)
    p.add_argument("--samples", type=int, default=15)
    p.add_argument("--budget", type=float, default=20.0)
    p.add_argument("--ref", type=Path)
    args = p.parse_args()
    base = {"backend": args.backend, "n": args.n, "deps": deps(),
            "python": sys.version.split()[0], "t_end": T_END}  # fmt: skip
    rows: dict[str, dict[str, Any]] = {}
    try:
        run(args, rows)
    except Exception as e:  # noqa: BLE001 -- every failure becomes a row
        msg = f"{type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}"
        for s in args.steps.split(","):
            rows.setdefault(s, {"step": s, "status": "error", "message": msg})
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    for r in rows.values():
        print(json.dumps(base | r | {"peak_rss_kb": rss}, default=repr))


if __name__ == "__main__":
    main()
