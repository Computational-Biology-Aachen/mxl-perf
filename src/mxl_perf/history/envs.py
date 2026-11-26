"""One throwaway uv venv per MxlPy version, with the deps current at its release.

Released versions come from PyPI (`mxlpy==X`, resolved with `--exclude-newer` one day
after its upload); anything else (HEAD, a SHA, an unreleased tag) is installed from the
meta-repo's pkg-py/MxlPy clone via `git+file://`, so nothing is checked out.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import shutil
import subprocess
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BUILD = ROOT / "build"
ENVS = BUILD / "envs"
MXLPY = (ROOT / "../../pkg-py/MxlPy").resolve()
PYTHON = "3.13"
# extras an old version lacks are skipped by uv
EXTRAS = "jax,native,native-wasm,sundials"


@dataclass(frozen=True)
class Version:
    label: str  # "0.40.0" or "HEAD" / short sha
    sha: str
    date: str  # ISO date of the release (PyPI upload) or commit
    pypi: bool

    @property
    def env(self) -> Path:
        return ENVS / self.label

    @property
    def python(self) -> Path:
        return self.env / "bin/python"


def git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(MXLPY), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def pypi_releases() -> dict[str, str]:
    """version -> first upload date, cached for a day."""
    cache = BUILD / "mxlpy-pypi.json"
    fresh = cache.exists() and (
        dt.datetime.now(dt.UTC).timestamp() - cache.stat().st_mtime < 86400
    )
    if not fresh:
        with urllib.request.urlopen(
            "https://pypi.org/pypi/mxlpy/json", timeout=30
        ) as r:
            data = json.load(r)
        out = {
            v: min(f["upload_time_iso_8601"] for f in files)[:10]
            for v, files in data["releases"].items()
            if files
        }
        BUILD.mkdir(exist_ok=True)
        cache.write_text(json.dumps(out, indent=1))
    return json.loads(cache.read_text())


def _key(v: str) -> tuple[int, ...]:
    return tuple(int(p) for p in v.split("."))


def released() -> list[str]:
    return sorted(pypi_releases(), key=_key)


def resolve(label: str) -> Version:
    """A PyPI version ("0.40.0"/"v0.40.0"), "HEAD", or any git ref of pkg-py/MxlPy."""
    v = label.removeprefix("v")
    releases = pypi_releases()
    if v in releases:
        return Version(
            v, git("rev-parse", "--short", f"v{v}^{{commit}}"), releases[v], pypi=True
        )
    sha = git("rev-parse", "--short", f"{label}^{{commit}}")
    date = git("log", "-1", "--format=%cs", sha)
    return Version("HEAD" if label == "HEAD" else sha, sha, date, pypi=False)


def default_versions(every: int = 5) -> list[str]:
    """Every `every`-th minor release plus HEAD."""
    picked = [v for v in released() if _key(v)[1] % every == 0 and _key(v)[1] > 0]
    return [*picked, "HEAD"]


def make_env(v: Version, *, rebuild: bool = False) -> Path:
    marker = v.env / ".mxl-perf-installed"
    stamp = f"{v.sha} {EXTRAS}"  # a moved HEAD or new extras rebuild the env
    if marker.exists() and marker.read_text().strip() != stamp:
        rebuild = True
    if rebuild and v.env.exists():
        shutil.rmtree(v.env)
    if marker.exists():
        return v.python
    ENVS.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["uv", "venv", "-q", "--python", PYTHON, str(v.env)], check=True, cwd=BUILD
    )
    # Deps as they were one day after the release/commit; this also overrides any
    # user-level exclude-newer, which would otherwise hide deps of recent versions.
    cutoff = (dt.date.fromisoformat(v.date) + dt.timedelta(days=1)).isoformat()
    if v.pypi:
        spec = [f"mxlpy[{EXTRAS}]=={v.label}"]
    else:
        spec = [f"mxlpy[{EXTRAS}] @ git+file://{MXLPY}@{git('rev-parse', v.sha)}"]
    spec += ["--exclude-newer", cutoff]
    install(v, spec)
    repairs = repair_imports(v, cutoff)
    (v.env / "mxl-perf-repairs.json").write_text(json.dumps(repairs))
    marker.write_text(stamp)
    return v.python


def install(v: Version, spec: list[str]) -> None:
    subprocess.run(
        ["uv", "pip", "install", "-q", "--python", str(v.python), "--torch-backend",
         "cpu", *spec],
        check=True,
        cwd=BUILD,  # keep uv away from mxl-perf's own pyproject
    )  # fmt: skip


# import name -> distribution, for modules old releases imported but didn't declare
ANSI = re.compile(r"\x1b\[[0-9;]*m")
DIST = {"sklearn": "scikit-learn", "yaml": "pyyaml", "libsbml": "python-libsbml"}


def repair_imports(v: Version, cutoff: str, attempts: int = 6) -> list[str]:
    """Install modules an old release imports unconditionally but only lists as extras."""
    repairs: list[str] = []
    for _ in range(attempts):
        res = subprocess.run(
            [str(v.python), "-I", "-c", "import mxlpy"], capture_output=True, text=True,
            check=False, cwd=BUILD,
        )  # fmt: skip
        if res.returncode == 0:
            return repairs
        # some old envs install a rich traceback hook that prints to stdout, in colour
        out = ANSI.sub("", res.stderr + res.stdout)
        m = re.search(r"No module named '([\w.]+)'", out)
        if m is None:
            last = out.strip().splitlines()[-1:] or [f"exit code {res.returncode}"]
            return [*repairs, f"import failed: {last[0]}"]
        mod = m.group(1).split(".")[0]
        dist = DIST.get(mod, mod)
        install(v, [dist, "--exclude-newer", cutoff])
        repairs.append(dist)
    return repairs


def repairs(v: Version) -> list[str]:
    path = v.env / "mxl-perf-repairs.json"
    return json.loads(path.read_text()) if path.exists() else []
