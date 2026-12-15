"""Static API surface of every MxlPy tag (and HEAD), read from `git archive`.

Per tag: files and LOC (package, hand-written tests, generated SBML test models and
examples separately), classes, top-level functions and methods, split public/private
(private = any name component starts with "_" and isn't a dunder, unless the object is
re-exported from a public module, e.g. `mxlpy.Model` from `mxlpy._kinetic_builder`), plus
the sorted public symbol list with call signatures, from which churn is derived.

`python -m mxl_perf.history.api` rewrites results/history/api.jsonl and api_symbols/.
"""

from __future__ import annotations

import ast
import io
import json
import re
import subprocess
import tarfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mxl_perf.history.envs import MXLPY, ROOT, git

OUT = ROOT / "results/history"
EXAMPLES = "example_models"
TESTS = "tests"
TEST_ASSETS = "tests/sbml/assets"  # generated: one model per SBML test-suite case


def tags() -> list[str]:
    out = git("tag", "--list", "v*").split()
    return sorted(out, key=lambda t: tuple(int(p) for p in t[1:].split(".")))


def archive(ref: str) -> dict[str, str]:
    """path -> source of every .py under src/ and tests/ at `ref`."""
    raw = subprocess.run(
        ["git", "-C", str(MXLPY), "archive", "--format=tar", ref, "src", TESTS],
        capture_output=True, check=True,
    ).stdout  # fmt: skip
    out = {}
    with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
        for m in tar:
            if m.isfile() and m.name.endswith(".py") and (f := tar.extractfile(m)):
                out[m.name] = f.read().decode("utf-8", errors="replace")
    return out


def private(name: str) -> bool:
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


def signature(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    """Parameter names, kinds and which have defaults; annotations are left out."""
    a = fn.args
    plain = a.posonlyargs + a.args
    first_default = len(plain) - len(a.defaults)  # defaults align to the end
    parts: list[str] = []
    for i, p in enumerate(plain):
        parts.append(p.arg + ("=" if i >= first_default else ""))
        if i == len(a.posonlyargs) - 1:
            parts.append("/")
    if a.vararg:
        parts.append("*" + a.vararg.arg)
    elif a.kwonlyargs:
        parts.append("*")
    parts += [
        k.arg + ("=" if d is not None else "")
        for k, d in zip(a.kwonlyargs, a.kw_defaults, strict=True)
    ]
    if a.kwarg:
        parts.append("**" + a.kwarg.arg)
    return "(" + ", ".join(parts) + ")"


@dataclass(frozen=True)
class Entry:
    kind: str  # classes | functions | methods
    module: str
    qual: str  # "Simulator.simulate"
    sig: str


def entries(module: str, tree: ast.Module) -> list[Entry]:
    # @overload stubs share a name: keep one entry, with the last (implementation) sig
    out: dict[str, Entry] = {}

    def visit(body: list[ast.stmt], prefix: str, kind: str) -> None:
        for node in body:
            if isinstance(node, ast.ClassDef):
                qual = f"{prefix}{node.name}"
                out[qual] = Entry("classes", module, qual, "")
                visit(node.body, f"{qual}.", "methods")
            elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                qual = f"{prefix}{node.name}"
                out[qual] = Entry(kind, module, qual, signature(node))

    visit(tree.body, "", "functions")
    return list(out.values())


def reexports(module: str, *, is_pkg: bool, tree: ast.Module) -> dict[str, str]:
    """`module.alias` -> where it comes from, for top-level `from x import name [as
    alias]` and plain `Alias = Name` assignments (e.g. `Model = KineticModelBuilder`)."""
    out = {}
    base = module.split(".") if is_pkg else module.split(".")[:-1]
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            if node.level:
                root = base[: len(base) - node.level + 1]
                src = ".".join([*root, *([node.module] if node.module else [])])
            else:
                src = node.module or ""
            for a in node.names:
                if a.name != "*":
                    out[f"{module}.{a.asname or a.name}"] = f"{src}.{a.name}"
        elif (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, ast.Name)
        ):
            out[f"{module}.{node.targets[0].id}"] = f"{module}.{node.value.id}"
    return out


def public_path(module: str) -> bool:
    return not any(private(p) for p in module.split("."))


def surface(ref: str) -> tuple[dict[str, Any], list[str]]:
    files = archive(ref)
    pkgs = Counter(
        p.split("/")[1] for p in files if p.startswith("src/") and p.count("/") >= 2
    )
    pkg = next(p for p, _ in pkgs.most_common() if p != EXAMPLES)
    all_entries: list[Entry] = []
    aliases: dict[str, str] = {}
    loc = n_files = ex_files = ex_loc = t_files = t_loc = a_files = a_loc = errors = 0
    for path, src in sorted(files.items()):
        lines = sum(1 for line in src.splitlines() if line.strip())
        if path.startswith(f"{TEST_ASSETS}/"):
            a_files, a_loc = a_files + 1, a_loc + lines
            continue
        if path.startswith(f"{TESTS}/"):
            t_files, t_loc = t_files + 1, t_loc + lines
            continue
        parts = Path(path).with_suffix("").parts[1:]
        if parts[0] == EXAMPLES:
            ex_files, ex_loc = ex_files + 1, ex_loc + lines
            continue
        if parts[0] != pkg:
            continue
        n_files, loc = n_files + 1, loc + lines
        is_pkg = parts[-1] == "__init__"
        module = ".".join(parts[:-1] if is_pkg else parts)
        try:
            tree = ast.parse(src)
        except SyntaxError:
            errors += 1
            continue
        all_entries += entries(module, tree)
        # re-exports are what a package __init__ imports; other modules' imports are
        # just for their own use
        if is_pkg and public_path(module):
            aliases |= reexports(module, is_pkg=is_pkg, tree=tree)

    # definition -> its public names (re-export chains followed to the definition)
    def target(name: str) -> str:
        for _ in range(10):
            if name not in aliases:
                break
            name = aliases[name]
        return name

    public_names: dict[str, list[str]] = {}
    for alias in aliases:
        public_names.setdefault(target(alias), []).append(alias)

    counts: Counter[str] = Counter()
    symbols: set[str] = set()
    for e in all_entries:
        top, _, rest = e.qual.partition(".")
        # listed under every public alias (Model and KineticModelBuilder), else under
        # its definition; counts still count the definition once
        names = [
            n
            for n in public_names.get(f"{e.module}.{top}", [])
            if not private(n.rsplit(".", 1)[1])
        ]
        if not names and public_path(e.module):
            names = [f"{e.module}.{top}"]
        is_public = bool(names) and not any(private(q) for q in e.qual.split("."))
        counts[f"{e.kind}_{'public' if is_public else 'private'}"] += 1
        if is_public:
            keyword = "class" if e.kind == "classes" else "def"
            for name in names:
                full = f"{name}.{rest}" if rest else name
                symbols.add(f"{keyword} {full}{e.sig}")
    row = {
        "pkg": pkg,
        "files": n_files,
        "loc": loc,
        **{
            k: {v: counts[f"{k}_{v}"] for v in ("public", "private")}
            for k in ("classes", "functions", "methods")
        },
        "public_names": len(symbols),  # symbols x public aliases
        "examples": {"files": ex_files, "loc": ex_loc},
        "tests": {"files": t_files, "loc": t_loc},
        "test_assets": {"files": a_files, "loc": a_loc},
        "parse_errors": errors,
    }
    # the package rename (modelbase2 -> mxlpy) shouldn't count as churn
    return row, sorted(re.sub(rf"\b{pkg}\.", "pkg.", s, count=1) for s in symbols)


def main() -> None:
    sym_dir = OUT / "api_symbols"
    sym_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for ref in [*tags(), "HEAD"]:
        sha = git("rev-parse", "--short", f"{ref}^{{commit}}")
        row, symbols = surface(ref)
        label = ref.removeprefix("v")
        rows.append({"version": label, "sha": sha,
                     "date": git("log", "-1", "--format=%cs", sha)} | row)  # fmt: skip
        (sym_dir / f"{label}.txt").write_text("\n".join(symbols) + "\n")
        print(f"{label}: {row['files']} files, {row['public_names']} public names")
    (OUT / "api.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


if __name__ == "__main__":
    main()
