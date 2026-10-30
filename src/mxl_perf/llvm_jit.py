"""Lowered model -> LLVM IR text -> machine code via llvmlite (no C compiler needed)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import llvmlite.binding as llvm
import sympy

if TYPE_CHECKING:
    from mxl_perf.lower import Lowered

_CMP = {
    sympy.StrictGreaterThan: "ogt",
    sympy.GreaterThan: "oge",
    sympy.StrictLessThan: "olt",
    sympy.LessThan: "ole",
    sympy.Equality: "oeq",
    sympy.Unequality: "one",
}
_LIBM = {sympy.exp: "exp", sympy.log: "log", sympy.tanh: "tanh", sympy.sinh: "sinh",
         sympy.cosh: "cosh", sympy.sin: "sin", sympy.cos: "cos", sympy.tan: "tan"}  # fmt: skip


class _Emit:
    def __init__(self) -> None:
        self.lines: list[str] = []
        self.env: dict[str, str] = {}
        self.memo: dict[sympy.Basic, str] = {}
        self.decls: set[str] = set()
        self.tmp = 0

    def _new(self, instr: str) -> str:
        self.tmp += 1
        reg = f"%r{self.tmp}"
        self.lines.append(f"  {reg} = {instr}")
        return reg

    def _call(self, fn: str, *args: str) -> str:
        self.decls.add(f"declare double @{fn}({', '.join('double' for _ in args)})")
        joined = ", ".join(f"double {a}" for a in args)
        return self._new(f"call double @{fn}({joined})")

    def _bin(self, op: str, a: str, b: str) -> str:
        return self._new(f"{op} double {a}, {b}")

    def _fold(self, op: str, args: tuple[sympy.Basic, ...]) -> str:
        out = self.value(args[0])
        for a in args[1:]:
            out = self._bin(op, out, self.value(a))
        return out

    def _pow(self, expr: sympy.Pow) -> str:
        base, exponent = expr.args
        if exponent == -1:
            return self._bin("fdiv", self._hex(1.0), self.value(base))
        if exponent.is_Integer and 2 <= int(exponent) <= 4:
            b = self.value(base)
            out = b
            for _ in range(int(exponent) - 1):
                out = self._bin("fmul", out, b)
            return out
        if exponent == sympy.Rational(1, 2):
            self.decls.add("declare double @llvm.sqrt.f64(double)")
            return self._new(f"call double @llvm.sqrt.f64(double {self.value(base)})")
        return self._call("pow", self.value(base), self.value(exponent))

    def _cond(self, cond: sympy.Basic) -> str:
        if cond in (sympy.true, sympy.false):
            return "true" if cond == sympy.true else "false"
        if isinstance(cond, (sympy.And, sympy.Or)):
            op = "and" if isinstance(cond, sympy.And) else "or"
            parts = [self._cond(c) for c in cond.args]
            out = parts[0]
            for p in parts[1:]:
                out = self._new(f"{op} i1 {out}, {p}")
            return out
        if isinstance(cond, sympy.Not):
            return self._new(f"xor i1 {self._cond(cond.args[0])}, true")
        pred = _CMP[type(cond)]
        return self._new(
            f"fcmp {pred} double {self.value(cond.lhs)}, {self.value(cond.rhs)}"
        )

    def _select(self, pred: str, args: tuple[sympy.Basic, ...]) -> str:
        out = self.value(args[0])
        for a in args[1:]:
            v = self.value(a)
            c = self._new(f"fcmp {pred} double {out}, {v}")
            out = self._new(f"select i1 {c}, double {out}, double {v}")
        return out

    def _compute(self, e: sympy.Basic) -> str:
        if e.is_Symbol:
            return self.env[e.name]
        if e.is_Number or e in (sympy.pi, sympy.E):
            return self._hex(float(e))
        if isinstance(e, sympy.Add):
            return self._fold("fadd", e.args)
        if isinstance(e, sympy.Mul):
            return self._fold("fmul", e.args)
        if isinstance(e, sympy.Pow):
            return self._pow(e)
        if isinstance(e, sympy.Piecewise):
            out = "0x7FF8000000000000"
            for val, cond in reversed(e.args):
                c = self._cond(cond)
                out = self._new(
                    f"select i1 {c}, double {self.value(val)}, double {out}"
                )
            return out
        if isinstance(e, sympy.Max):
            return self._select("ogt", e.args)
        if isinstance(e, sympy.Min):
            return self._select("olt", e.args)
        if isinstance(e, sympy.Abs):
            self.decls.add("declare double @llvm.fabs.f64(double)")
            return self._new(
                f"call double @llvm.fabs.f64(double {self.value(e.args[0])})"
            )
        if type(e) in _LIBM:
            return self._call(_LIBM[type(e)], self.value(e.args[0]))
        msg = f"LLVM backend does not support {type(e).__name__}"
        raise NotImplementedError(msg)

    @staticmethod
    def _hex(value: float) -> str:
        import struct

        return "0x" + struct.pack(">d", value).hex().upper()

    def value(self, e: sympy.Basic) -> str:
        if e not in self.memo:
            self.memo[e] = self._compute(e)
        return self.memo[e]


def to_llvm_ir(low: Lowered) -> str:
    em = _Emit()
    em.env["t"] = "%t"

    def load(ptr: str, i: int, name: str) -> None:
        em.lines.append(f"  %{name}.p = getelementptr double, ptr {ptr}, i64 {i}")
        em.lines.append(f"  %{name} = load double, ptr %{name}.p")
        em.env[name] = f"%{name}"

    for i in range(low.n):
        load("%y", i, f"y{i}")
    for i in range(len(low.pars)):
        load("%pars", i, f"p{i}")
    for name, expr in low.assignments:
        em.env[name] = em.value(expr)
        em.memo.clear()
    for i, expr in enumerate(low.dydt):
        v = em.value(expr)
        em.lines.append(f"  %out{i} = getelementptr double, ptr %dydt, i64 {i}")
        em.lines.append(f"  store double {v}, ptr %out{i}")
    return "\n".join(
        [
            *sorted(em.decls),
            "define void @fcn(i32 %n, double %t, ptr %y, ptr %dydt, ptr %pars) {",
            *em.lines,
            "  ret void",
            "}",
            "",
        ]
    )


class Jit:
    def __init__(self, ir: str) -> None:
        llvm.initialize_native_target()
        llvm.initialize_native_asmprinter()
        llvm.load_library_permanently("libm.so.6")
        target = llvm.Target.from_default_triple()
        self.tm = target.create_target_machine(opt=2)
        mod = llvm.parse_assembly(ir)
        mod.verify()
        pto = llvm.create_pipeline_tuning_options(speed_level=2)
        pb = llvm.create_pass_builder(self.tm, pto)
        pb.getModulePassManager().run(mod, pb)
        self.engine = llvm.create_mcjit_compiler(mod, self.tm)
        self.engine.finalize_object()
        self.ptr = self.engine.get_function_address("fcn")
