"""Every strategy behind one interface: prepare once, then run one simulation."""

from __future__ import annotations

import ctypes as ct
import json
import math
import subprocess
import time
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.integrate import solve_ivp

from mxl_perf import codegen_c, hairer
from mxl_perf.hairer import BUILD, ROOT

if TYPE_CHECKING:
    from collections.abc import Callable

    from mxlpy import Model

    from mxl_perf.lower import Lowered
    from mxl_perf.models import Bench

SCIPY_METHOD = {
    "radau": "Radau",
    "dop853": "DOP853",
    "dopri5": "RK45",
    "lsoda": "LSODA",
}
HAIRER_SOLVER = {
    "radau": "radau5",
    "dop853": "dop853",
    "dopri5": "dopri5",
    "lsoda": "lsoda",
}
NMAX = 2_000_000


@dataclass
class Outcome:
    ok: bool
    n_steps: int
    y_end: np.ndarray
    nfev: int | None = None
    njev: int | None = None
    message: str = ""


@dataclass
class Strategy:
    bench: Bench
    model: Model
    low: Lowered
    solver: str
    rtol: float
    atol: float
    setup: dict[str, float] = field(default_factory=dict)
    y0: np.ndarray = field(init=False)
    pars: np.ndarray = field(init=False)
    name = ""
    family = ""
    solvers: tuple[str, ...] = ("radau", "dop853", "dopri5")

    def __post_init__(self) -> None:
        self.y0 = self.low.y0 * self.bench.y0_scale
        self.pars = self.low.pars

    def prepare(self) -> None:
        return

    def run(self) -> Outcome:
        raise NotImplementedError

    def rhs_once(self, t: float, y: np.ndarray) -> np.ndarray | None:
        return None

    def _timed(self, key: str, fn: Callable[[], Any]) -> Any:
        start = time.perf_counter()
        out = fn()
        self.setup[key] = time.perf_counter() - start
        return out


class _ScipyBase(Strategy):
    family = "scipy"
    solvers = ("radau", "lsoda", "dop853", "dopri5")
    fun: Callable[[float, np.ndarray], Any]

    def run(self) -> Outcome:
        s = solve_ivp(
            self.fun,
            (0.0, self.bench.t_end),
            self.y0,
            method=SCIPY_METHOD[self.solver],
            rtol=self.rtol,
            atol=self.atol,
        )
        return Outcome(s.status == 0, len(s.t), s.y[:, -1], s.nfev, s.njev, s.message)

    def rhs_once(self, t: float, y: np.ndarray) -> np.ndarray:
        return np.asarray(self.fun(t, y), dtype=float)


class P0Model(_ScipyBase):
    name = "P0"

    def prepare(self) -> None:
        self.fun = self.model


class P0Simulator(Strategy):
    """The full user-facing path, including result assembly."""

    name = "P0sim"
    family = "scipy"
    solvers = ("radau", "lsoda")

    def run(self) -> Outcome:
        from mxlpy import Simulator
        from mxlpy.integrators import Scipy

        y0 = dict(zip(self.low.var_names, self.y0, strict=True))
        sim = Simulator(
            self.model,
            y0=y0,
            integrator=partial(Scipy, method=SCIPY_METHOD[self.solver]),
            test_run=False,
        )
        res = sim.simulate(self.bench.t_end).get_result().value
        if isinstance(res, Exception):
            return Outcome(ok=False, n_steps=0, y_end=self.y0, message=str(res))
        values = res.variables
        return Outcome(True, len(values), values[self.low.var_names].to_numpy()[-1])


class P0SimulatorRaw(P0Simulator):
    """P0sim, reading the simulator's raw variables and skipping all derived values."""

    name = "P0simraw"

    def run(self) -> Outcome:
        from mxlpy import Simulator
        from mxlpy.integrators import Scipy

        y0 = dict(zip(self.low.var_names, self.y0, strict=True))
        sim = Simulator(
            self.model,
            y0=y0,
            integrator=partial(Scipy, method=SCIPY_METHOD[self.solver]),
            test_run=False,
        )
        sim.simulate(self.bench.t_end)
        if sim.variables is None:
            return Outcome(ok=False, n_steps=0, y_end=self.y0, message="failed")
        values = sim.variables[-1]
        return Outcome(True, len(values), values[self.low.var_names].to_numpy()[-1])


class _MxlpyNative(Strategy):
    """MxlPy's own Native integrator, through the user-facing `Simulator`."""

    family = "mxlpy-native"
    solvers = ("radau",)
    backend = "llvm"
    method = "Radau"
    reuse_jacobian = False

    def _simulator(self) -> Any:
        from mxlpy import Native, Simulator

        y0 = dict(zip(self.low.var_names, self.y0, strict=True))
        integrator = partial(
            Native, backend=self.backend, method=self.method,
            reuse_jacobian=self.reuse_jacobian, rtol=self.rtol, atol=self.atol,
        )  # fmt: skip
        return Simulator(self.model, y0=y0, integrator=integrator, test_run=False)

    def prepare(self) -> None:
        self._timed("compile_s", self._simulator)

    def run(self) -> Outcome:
        res = self._simulator().simulate(self.bench.t_end).get_result().value
        if isinstance(res, Exception):
            return Outcome(ok=False, n_steps=0, y_end=self.y0, message=str(res))
        values = res.variables
        return Outcome(True, len(values), values[self.low.var_names].to_numpy()[-1])


class MxlpyNativeLlvm(_MxlpyNative):
    name = "MN"


class MxlpyNativeReuse(_MxlpyNative):
    name = "MNreuse"
    reuse_jacobian = True


class MxlpyNativeWasm(_MxlpyNative):
    name = "MNwasm"
    backend = "wasm"


class MxlpyNativeLsoda(_MxlpyNative):
    name = "MNlsoda"
    solvers = ("lsoda",)
    method = "LSODA"


class MxlpyNativeWasmLsoda(MxlpyNativeLsoda):
    name = "MNwasmlsoda"
    backend = "wasm"


class _MxlpyNativeRaw(_MxlpyNative):
    """Reads the simulator's raw variables, skipping all derived values."""

    def run(self) -> Outcome:
        sim = self._simulator().simulate(self.bench.t_end)
        if sim.variables is None:
            return Outcome(ok=False, n_steps=0, y_end=self.y0, message="failed")
        values = sim.variables[-1]
        return Outcome(True, len(values), values[self.low.var_names].to_numpy()[-1])


class MxlpyNativeRawLlvm(_MxlpyNativeRaw):
    name = "MNraw"


class MxlpyNativeRawReuse(_MxlpyNativeRaw):
    name = "MNreuseraw"
    reuse_jacobian = True


class MxlpyNativeRawWasm(_MxlpyNativeRaw):
    name = "MNwasmraw"
    backend = "wasm"


class MxlpyNativeRawLsoda(_MxlpyNativeRaw):
    name = "MNlsodaraw"
    solvers = ("lsoda",)
    method = "LSODA"


class MxlpyNativeRawWasmLsoda(MxlpyNativeRawLsoda):
    name = "MNwasmlsodaraw"
    backend = "wasm"


class _OverflowSafeMath:
    """Generated code calls `math.exp`, which raises where the model's `np.exp` gives inf."""

    log = staticmethod(math.log)
    pi = math.pi
    e = math.e

    @staticmethod
    def exp(x: float) -> float:
        try:
            return math.exp(x)
        except OverflowError:
            return math.inf

    def __class_getitem__(cls, _: Any) -> None:
        return None


class P1Flat(_ScipyBase):
    name = "P1"

    def prepare(self) -> None:
        from mxlpy.meta import generate_model_code_py

        code = self._timed("codegen_s", lambda: generate_model_code_py(self.model))
        ns: dict[str, Any] = {}
        self._timed("compile_s", lambda: exec(code.imports + "\n" + code.model, ns))  # noqa: S102
        ns["math"] = _OverflowSafeMath
        self.fun = ns["model"]


class P2NumbaWrapped(_ScipyBase):
    name = "P2"

    def prepare(self) -> None:
        import numba

        from mxl_perf.codegen_py import to_numba_array_fn

        src = self._timed("codegen_s", lambda: to_numba_array_fn(self.low))

        def build() -> Any:
            ns: dict[str, Any] = {"np": np, "math": __import__("math")}
            exec(src, ns)  # noqa: S102
            fn = numba.njit(ns["rhs"])
            fn(0.0, self.y0, self.pars)
            return fn

        rhs = self._timed("compile_s", build)
        pars = self.pars
        self.fun = lambda t, y: rhs(t, y, pars)


def _compile_c(st: Strategy, opt: tuple[str, ...] = ("-O2",)) -> ct.CDLL:
    tag = f"{st.bench.name}-{st.name}-{'_'.join(o.strip('-') for o in opt)}"
    src, so = BUILD / f"{tag}.c", BUILD / f"{tag}.so"
    st._timed("codegen_s", lambda: src.write_text(codegen_c.to_c(st.low)))
    st._timed("compile_s", lambda: codegen_c.compile_shared(src, so, opt))
    return ct.CDLL(str(so))


class P3Ctypes(_ScipyBase):
    name = "P3ctypes"

    def prepare(self) -> None:
        lib = _compile_c(self)
        fn = lib.fcn
        fn.restype = None
        fn.argtypes = [ct.c_int, ct.c_double, ct.c_void_p, ct.c_void_p, ct.c_void_p]
        n, pars = self.low.n, self.pars.ctypes.data
        empty = np.empty

        # scipy keeps a reference to each returned array, so dydt can't be reused.
        # scipy's numerical Jacobian iterates y.T, handing over strided columns.
        def fun(t: float, y: np.ndarray) -> np.ndarray:
            if not y.flags.c_contiguous:
                y = y.copy()
            dydt = empty(n)
            fn(n, t, y.ctypes.data, dydt.ctypes.data, pars)
            return dydt

        self.fun = fun


class P3Cffi(_ScipyBase):
    name = "P3cffi"

    def prepare(self) -> None:
        import cffi

        _compile_c(self)
        ffi = cffi.FFI()
        ffi.cdef("void fcn(int, double, const double *, double *, const double *);")
        so = BUILD / f"{self.bench.name}-{self.name}-O2.so"
        fn = ffi.dlopen(str(so)).fcn
        n = self.low.n
        cpars = ffi.from_buffer("double[]", self.pars)
        from_buffer, empty = ffi.from_buffer, np.empty

        def fun(t: float, y: np.ndarray) -> np.ndarray:
            if not y.flags.c_contiguous:
                y = y.copy()
            dydt = empty(n)
            fn(n, t, from_buffer("double[]", y), from_buffer("double[]", dydt), cpars)
            return dydt

        self._keep = (ffi, cpars)
        self.fun = fun


class _NativeBase(Strategy):
    family = "hairer"
    solvers = ("radau", "lsoda", "dop853", "dopri5")
    ptr: int

    def _bind(self) -> None:
        self.lib = hairer.load()
        subprocess.run(["make", "-s", "-C", str(ROOT / "c"), "shim"], check=True)
        self.shim = ct.CDLL(str(BUILD / "shim.so"))
        self.shim.shim_set.argtypes = [ct.c_void_p]
        self.shim.shim_set.restype = None
        self.shim.shim_count.restype = ct.c_long

    def run(self) -> Outcome:
        r = hairer.integrate(
            self.lib, self.ptr, HAIRER_SOLVER[self.solver], self.y0, self.pars,
            self.bench.t_end, self.rtol, self.atol, nmax=NMAX,
        )  # fmt: skip
        return Outcome(r.idid > 0, r.n_steps, r.y[-1], message=f"idid={r.idid}")

    def count_nfev(self) -> int:
        self.shim.shim_set(self.ptr)
        shim_ptr = ct.cast(self.shim.shim_fcn, ct.c_void_p).value
        hairer.integrate(
            self.lib, shim_ptr, HAIRER_SOLVER[self.solver], self.y0, self.pars,
            self.bench.t_end, self.rtol, self.atol, nmax=NMAX,
        )  # fmt: skip
        return int(self.shim.shim_count())

    def rhs_once(self, t: float, y: np.ndarray) -> np.ndarray:
        fn = hairer.MODEL_FN(self.ptr)
        dydt = np.empty(self.low.n)
        y = np.asarray(y, dtype=float)
        fn(self.low.n, t, y.ctypes.data_as(hairer.DP), dydt.ctypes.data_as(hairer.DP),
           self.pars.ctypes.data_as(hairer.DP))  # fmt: skip
        return dydt


# MODEL_FN with raw addresses instead of POINTER(c_double): same C ABI, cheaper per call.
_PY_MODEL_FN = ct.CFUNCTYPE(
    None, ct.c_int, ct.c_double, ct.c_void_p, ct.c_void_p, ct.c_void_p
)


class N0PyModel(_NativeBase):
    """Native loop, Python model: `Model.__call__`, the RHS P0 hands scipy, called back from C."""

    name = "N0"

    def prepare(self) -> None:
        self._bind()
        n, model = self.low.n, self.model
        views: dict[int, np.ndarray] = {}

        def view(addr: int) -> np.ndarray:
            v = views.get(addr)
            if v is None:
                v = views[addr] = np.ctypeslib.as_array(
                    (ct.c_double * n).from_address(addr)
                )
            return v

        def fcn(_n: int, t: float, y: int, dydt: int, _pars: int) -> None:
            view(dydt)[:] = model(t, view(y))

        self.cb = _PY_MODEL_FN(fcn)
        self.ptr = ct.cast(self.cb, ct.c_void_p).value


class N1CShared(_NativeBase):
    name = "N1"

    def prepare(self) -> None:
        self._bind()
        self.so = _compile_c(self)
        self.ptr = ct.cast(self.so.fcn, ct.c_void_p).value


class N2NumbaCfunc(_NativeBase):
    name = "N2"

    def prepare(self) -> None:
        self._bind()
        import numba

        from mxl_perf.codegen_py import to_numba_cfunc

        src = self._timed("codegen_s", lambda: to_numba_cfunc(self.low))

        def build() -> Any:
            ns: dict[str, Any] = {"math": __import__("math")}
            exec(src, ns)  # noqa: S102
            sig = "void(int32, float64, CPointer(float64), CPointer(float64), CPointer(float64))"
            cf = numba.cfunc(sig)(ns["fcn"])
            _ = cf.address
            return cf

        self.cf = self._timed("compile_s", build)
        self.ptr = self.cf.address


class N3Llvm(_NativeBase):
    name = "N3"

    def prepare(self) -> None:
        self._bind()
        from mxl_perf.llvm_jit import Jit, to_llvm_ir

        ir = self._timed("codegen_s", lambda: to_llvm_ir(self.low))
        self.jit = self._timed("compile_s", lambda: Jit(ir))
        self.ptr = self.jit.ptr


def export_wat(st: Strategy) -> dict[str, Any]:
    """model.ts -> WAT through mxlweb-core's own `buildWat`, cached per model."""
    from mxlpy.meta import generate_model_code_mxlweb

    # Under node/ so model.ts can resolve mxlweb-core from node_modules.
    out = ROOT / "node/.wat" / st.bench.name
    out.mkdir(parents=True, exist_ok=True)
    ts = st._timed("codegen_s", lambda: generate_model_code_mxlweb(st.model))
    (out / "model.ts").write_text(ts)
    st._timed(
        "tsx_export_s",
        lambda: subprocess.run(
            ["node_modules/.bin/tsx", "--conditions=svelte", "export-wat.ts", str(out)],
            cwd=ROOT / "node", check=True, capture_output=True,
        ),
    )  # fmt: skip
    data = json.loads((out / "model.json").read_text())
    # mxlweb sanitises names differently (Light-harvesting -> Light_harvesting, not
    # MxlPy's Light_minus_harvesting), but keeps the order. The gates catch a wrong map.
    if len(data["varNames"]) != st.low.n:
        msg = "mxlweb and MxlPy disagree on the number of variables"
        raise ValueError(msg)
    data["y0"] = [float(v) for v in st.y0]
    data["order"] = list(range(st.low.n))
    return data


class W1Wasmtime(Strategy):
    name = "W1"
    family = "wasm"
    solvers = ("radau", "dop853", "dopri5")
    wasm_math = False

    def prepare(self) -> None:
        import wasmtime as wt

        data = export_wat(self)
        self.order = data["order"]
        self.y0w = np.array(data["y0"])
        self.parsw = np.array(data["pars"]) if data["pars"] else np.zeros(1)
        self.engine = wt.Engine()
        self.store = wt.Store(self.engine)
        static = ROOT.parents[1] / "pkg-js/mxlweb-core/static/wasm"

        def build() -> None:
            self.solver_mod = wt.Module.from_file(
                self.engine, str(static / "radau5.wasm")
            )
            self.model_mod = wt.Module(self.engine, data["wat"])

        self._timed("compile_s", build)

        def inst() -> None:
            ft = wt.FuncType([wt.ValType.i32()], [wt.ValType.i32()])
            resize = wt.Func(self.store, ft, lambda _: 0)
            self.em = wt.Instance(self.store, self.solver_mod, [resize]).exports(
                self.store
            )
            if "__wasm_call_ctors" in self.em:
                self.em["__wasm_call_ctors"](self.store)
            self.memory = self.em["memory"]
            self.table = self.em["__indirect_function_table"]
            imports = []
            for imp in self.model_mod.imports:
                if imp.module == "env":
                    imports.append(self.memory)
                else:
                    imports.append(self._math_import(imp.name))
            self.model_exports = wt.Instance(
                self.store, self.model_mod, imports
            ).exports(self.store)
            self.fcn = self.model_exports["fcn"]
            self.idx = self.table.grow(self.store, 1, self.fcn)

        self._timed("instantiate_s", inst)
        n = self.low.n
        self.y_ptr = self.em["malloc"](self.store, n * 8)
        self.d_ptr = self.em["malloc"](self.store, n * 8)
        self.p_ptr = self.em["malloc"](self.store, len(self.parsw) * 8)
        self._heap(self.p_ptr, len(self.parsw))[:] = self.parsw

    def _math_import(self, name: str) -> Any:
        import math

        import wasmtime as wt

        fns = {
            "max": max,
            "min": min,
            "rem": math.fmod,
            "exp": _OverflowSafeMath.exp,
            "log": math.log,
        }
        fn = fns.get(name) or getattr(math, name)
        nargs = 2 if name in {"pow", "max", "min", "rem"} else 1
        ft = wt.FuncType([wt.ValType.f64()] * nargs, [wt.ValType.f64()])
        return wt.Func(self.store, ft, fn)

    def _heap(self, ptr: int, n: int) -> np.ndarray:
        base = self.memory.data_ptr(self.store)
        addr = ct.addressof(base.contents) + ptr
        return np.ctypeslib.as_array((ct.c_double * n).from_address(addr))

    def run(self) -> Outcome:
        s, n = self.store, self.low.n
        self._heap(self.y_ptr, n)[:] = self.y0w
        self.em["set_model_fn"](s, self.idx)
        self.em["init_output"](s, 1000, n)
        idid = self.em[f"run_{HAIRER_SOLVER[self.solver]}"](
            s, n, 0.0, self.bench.t_end, self.y_ptr, self.p_ptr,
            self.rtol, self.atol, 0.0, NMAX,
        )  # fmt: skip
        steps = self.em["get_out_n"](s)
        t_out = self._heap(self.em["get_out_t"](s), steps).copy()
        y_out = self._heap(self.em["get_out_y"](s), steps * n).copy()
        _ = (t_out, y_out)
        self.em["free_output"](s) if "free_output" in self.em else None
        y_end = self._heap(self.y_ptr, n).copy()[self.order]
        return Outcome(idid > 0, steps, y_end, message=f"idid={idid}")

    def rhs_once(self, t: float, y: np.ndarray) -> np.ndarray:
        n = self.low.n
        by_var = np.empty(n)
        by_var[self.order] = np.arange(n)
        self._heap(self.y_ptr, n)[np.argsort(self.order)] = 0.0
        heap = self._heap(self.y_ptr, n)
        for pos, idx in enumerate(self.order):
            heap[idx] = y[pos]
        self.fcn(self.store, n, t, self.y_ptr, self.d_ptr, self.p_ptr)
        return self._heap(self.d_ptr, n).copy()[self.order]


class W1bWasmMath(W1Wasmtime):
    """W1, but math imports resolve to libm compiled to wasm, not to Python."""

    name = "W1b"

    def _math_import(self, name: str) -> Any:
        import wasmtime as wt

        if not hasattr(self, "_libm"):
            mod = wt.Module.from_file(self.engine, str(BUILD / "wasm_math.wasm"))
            imports = [wt.Func(self.store, i.type, lambda *_: 0) for i in mod.imports]
            self._libm = wt.Instance(self.store, mod, imports).exports(self.store)
        return self._libm[f"wm_{name}"]


class J1Jax(Strategy):
    name = "J1"
    family = "jax"
    solvers = ("radau", "dop853", "dopri5")

    def prepare(self) -> None:
        import diffrax as dfx
        import jax
        import jax.numpy as jnp
        from mxlpy.meta import generate_model_code_jax

        jax.config.update("jax_enable_x64", True)
        code = self._timed("codegen_s", lambda: generate_model_code_jax(self.model))
        ns: dict[str, Any] = {}
        exec(code.imports + "\n" + code.model, ns)  # noqa: S102
        rhs = ns["model"]
        solver = {
            "radau": dfx.Kvaerno5(),
            "dop853": dfx.Dopri8(),
            "dopri5": dfx.Dopri5(),
        }[self.solver]
        ctrl = dfx.PIDController(rtol=self.rtol, atol=self.atol)
        term = dfx.ODETerm(lambda t, y, a: rhs(t, y, a))
        t_end = self.bench.t_end
        args = jnp.zeros(0)

        @jax.jit
        def solve(y0: Any) -> Any:
            return dfx.diffeqsolve(
                term, solver, t0=0.0, t1=t_end, dt0=None, y0=y0, args=args,
                saveat=dfx.SaveAt(t1=True), stepsize_controller=ctrl,
                max_steps=NMAX, throw=False,
            )  # fmt: skip

        self.solve = solve
        self.rhs_jit = jax.jit(lambda t, y: rhs(t, y, args))
        self.y0j = jnp.asarray(self.y0)
        self._timed("compile_s", lambda: jax.block_until_ready(solve(self.y0j).ys))

    def run(self) -> Outcome:
        import diffrax as dfx
        import jax

        sol = self.solve(self.y0j)
        jax.block_until_ready(sol.ys)
        ok = bool(sol.result == dfx.RESULTS.successful)
        steps = int(sol.stats["num_accepted_steps"])
        return Outcome(ok, steps, np.asarray(sol.ys)[-1], message=str(sol.result))

    def rhs_once(self, t: float, y: np.ndarray) -> np.ndarray:
        return np.asarray(self.rhs_jit(t, np.asarray(y)))


REGISTRY: dict[str, type[Strategy]] = {
    c.name: c
    for c in (
        P0Model, P0Simulator, P1Flat, P2NumbaWrapped, P3Ctypes, P3Cffi,
        N0PyModel, N1CShared, N2NumbaCfunc, N3Llvm, W1Wasmtime, W1bWasmMath, J1Jax,
        MxlpyNativeLlvm, MxlpyNativeReuse, MxlpyNativeWasm, P0SimulatorRaw,
        MxlpyNativeRawLlvm, MxlpyNativeRawReuse, MxlpyNativeRawWasm,
        MxlpyNativeLsoda, MxlpyNativeRawLsoda, MxlpyNativeWasmLsoda,
        MxlpyNativeRawWasmLsoda,
    )
}  # fmt: skip
