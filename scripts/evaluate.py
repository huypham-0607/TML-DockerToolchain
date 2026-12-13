"""
Scores the pipeline against the hand-made reference Dockerfiles (references/).

For each repository in references/repos.txt:
  1. clone it at the pinned commit into references/.repos/<name>;
  2. let the pipeline make an image:
       template mode (default): generate_dockerfile, then one build_image. No LLM, no API key.
       agent mode (--agent):    the full agent (needs the LLM API key; 10-40 minutes per repository);
  3. score the image:
       builds   did the pipeline produce an image?
       python   Python major.minor, same as the reference image?
       torch    torch / torchvision versions (without +cpu / +cuNNN), same as the reference?
       smoke    does references/<name>/smoke.py pass in the pipeline's image (no network)?
     packages every installed package (pip list) against the reference image: same version,
              different version, missing from the pipeline's image, or extra in it;
  4. add the rows to runs/eval/results.json (one row per repository, mode and model: a new run
     replaces that row and keeps the others) and write runs/eval/results.md from all rows, each
     repository's rows together (template first, then each model).

Other agents: --model runs the same tools with another LLM (LLM_MODEL), and --provider with another
provider (LLM_PROVIDER: rcac, openai or anthropic). Each model keeps its own rows, so the table compares them.

The reference images (tml-ref/<name>:latest) come from references/run.sh. Without them, the
python / torch columns show the pipeline's versions only.

Usage:
    uv run python -m scripts.evaluate                    # template mode, all of them
    uv run python -m scripts.evaluate ffb ep_bnp         # some of them
    uv run python -m scripts.evaluate --agent ffb        # full agent on FFB
    uv run python -m scripts.evaluate --agent --model qwen3.6:27b ffb   # the same, another LLM
    uv run python -m scripts.evaluate --agent --provider anthropic ffb  # the same, with Claude
    uv run python -m scripts.evaluate --skip-build ffb   # re-score the image built last time
    uv run python -m scripts.evaluate --clean            # remove the images it made at the end
    uv run python -m scripts.evaluate --fresh            # forget earlier results first
    uv run python -m scripts.evaluate --jobs 3 ffb uap deeplift           # 3 at a time
    uv run python -m scripts.evaluate --agent --jobs 3 ffb uap deeplift   # the same, full agent

--jobs N runs N repositories at the same time, in one process: each one's output goes to
runs/eval/logs/<name>-<template|agent-<model>>.out, the terminal shows one line per finished repository,
and results.json is written once at the end. In agent mode the runs share one model and its rate limiter,
so the provider's limit holds in total (RCAC: 20 requests a minute per user). Each smoke test gets
<CPU threads> / N threads (OMP_NUM_THREADS), so parallel tests do not oversubscribe the CPU.
Ctrl+C stops starting new repositories; the ones already running finish first.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFERENCES = ROOT / "references"
CLONES = REFERENCES / ".repos"
OUT = ROOT / "runs" / "eval"
SMOKE_TIMEOUT = 1800
# CPU threads for each smoke test (OMP_NUM_THREADS and the BLAS equivalents); set by --jobs. None: the
# image's default, all CPUs. Several tests that each use every CPU slow each other down more than N-fold.
SMOKE_THREADS: int | None = None
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")

AGENT_PROMPT = ("Containerize the repository at {repo} so that its code can run. "
                "At the end, show the final Dockerfile you used.")

# Prints the versions in an image as one JSON line; a missing package is null
VERSION_PROBE = r"""
import json, sys
v = {"python": "%d.%d" % sys.version_info[:2]}
for name in ("torch", "torchvision"):
    try:
        v[name] = __import__(name).__version__
    except Exception:
        v[name] = None
print("VERSIONS " + json.dumps(v))
"""


@dataclass
class Result:
    name: str
    mode: str
    image: str = ""
    built: bool = False
    build_note: str = ""
    versions: dict = field(default_factory=dict)
    reference_versions: dict = field(default_factory=dict)
    smoke_passed: bool | None = None
    smoke_tail: str = ""
    agent: dict = field(default_factory=dict)
    seconds: float = 0.0
    model: str = ""   # agent mode: the LLM that drove the tools
    packages: dict = field(default_factory=dict)   # compare_packages() against the reference image


# Every agent run before the model column existed used the default model.
LEGACY_AGENT_MODEL = "gpt-oss:120b"


def current_model() -> str:
    """The model make_model() will use: LLM_MODEL, else the provider's default (reads .env first)."""
    from src.llm import PROVIDERS  # importing src.llm loads .env

    provider = os.environ.get("LLM_PROVIDER", "rcac").lower()
    return os.environ.get("LLM_MODEL") or PROVIDERS.get(provider, PROVIDERS["rcac"])["model"]


# ---------------------------------------------------------------- helpers

def read_repos(path: Path = REFERENCES / "repos.txt") -> dict[str, tuple[str, str]]:
    """name -> (url, commit), in file order."""
    repos = {}
    for line in path.read_text().splitlines():
        parts = line.split()
        if parts and not parts[0].startswith("#"):
            repos[parts[0]] = (parts[1], parts[2])
    return repos


def clone(name: str, url: str, commit: str) -> Path:
    """The repository at `commit` in references/.repos/<name> (cloned on first use)."""
    path = CLONES / name
    if not (path / ".git").is_dir():
        CLONES.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--quiet", url, str(path)], check=True)
    if subprocess.run(["git", "-C", str(path), "cat-file", "-e", f"{commit}^{{commit}}"], capture_output=True).returncode:
        subprocess.run(["git", "-C", str(path), "fetch", "--quiet", "origin", commit], check=True)
    subprocess.run(["git", "-C", str(path), "checkout", "--quiet", commit], check=True)
    return path


def image_exists(tag: str) -> bool:
    return subprocess.run(["docker", "image", "inspect", tag], capture_output=True).returncode == 0


def probe_versions(image: str) -> dict:
    """Python / torch / torchvision versions inside `image`; {} if the probe cannot run."""
    p = subprocess.run(["docker", "run", "--rm", "--network", "none", image, "python", "-c", VERSION_PROBE],
                       capture_output=True, text=True, timeout=300)
    for line in p.stdout.splitlines():
        if line.startswith("VERSIONS "):
            return json.loads(line[len("VERSIONS "):])
    return {}


# Build tools and the NVIDIA libraries that come with CUDA builds of torch: not part of what a repo needs
PACKAGES_IGNORED = {"pip", "setuptools", "wheel"}
PACKAGE_PREFIXES_IGNORED = ("nvidia-", "triton", "cuda-")


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def probe_packages(image: str) -> dict:
    """{normalized name: version without +local} of the Python packages in `image`; {} if it cannot run."""
    try:
        p = subprocess.run(["docker", "run", "--rm", "--network", "none", image,
                            "python", "-m", "pip", "list", "--format=freeze", "--disable-pip-version-check"],
                           capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        return {}
    pkgs = {}
    for line in p.stdout.splitlines():
        name, sep, version = line.strip().partition("==")
        if sep and name:
            pkgs[_norm(name)] = public(version.strip())
    return pkgs


def compare_packages(got: dict, ref: dict) -> dict:
    """Package-by-package comparison of a pipeline image with its reference image."""
    def keep(n):
        return n not in PACKAGES_IGNORED and not n.startswith(PACKAGE_PREFIXES_IGNORED)

    got = {n: v for n, v in got.items() if keep(n)}
    ref = {n: v for n, v in ref.items() if keep(n)}
    common = sorted(set(got) & set(ref))
    return {
        "reference": len(ref),
        "same": {n: got[n] for n in common if got[n] == ref[n]},
        "different": {n: [got[n], ref[n]] for n in common if got[n] != ref[n]},   # [pipeline, reference]
        "missing": sorted(set(ref) - set(got)),   # in the reference image, not in the pipeline's
        "extra": sorted(set(got) - set(ref)),
    }


def packages_cell(c: dict) -> str:
    if not c or not c.get("reference"):
        return "-"
    same = len(c["same"])
    return f"{same}/{c['reference']} same ({100 * same // c['reference']}%)"


def run_smoke(image: str, smoke: Path) -> tuple[bool, str]:
    """Pipes the reference smoke test into `image`, without network. (passed, last lines)."""
    threads = [f"--env={v}={SMOKE_THREADS}" for v in THREAD_VARS] if SMOKE_THREADS else []
    try:
        with smoke.open() as script:
            p = subprocess.run(["docker", "run", "--rm", "-i", "--network", "none", *threads, image, "python", "-"],
                               stdin=script, capture_output=True, text=True, timeout=SMOKE_TIMEOUT)
    except subprocess.TimeoutExpired:
        return False, f"timed out after {SMOKE_TIMEOUT}s"
    passed = p.returncode == 0 and "SMOKE OK" in p.stdout
    # a pass: the end of the normal output; a failure: the end of the errors (the traceback)
    text = p.stdout if passed or not p.stderr.strip() else p.stderr
    return passed, "\n".join(text.strip().splitlines()[-12:])


def public(version: str | None) -> str | None:
    """'1.13.1+cpu' -> '1.13.1'."""
    return version.split("+")[0] if version else version


def compare(field_name: str, got: dict, want: dict) -> str:
    """One table cell: the pipeline's version, and whether it matches the reference."""
    g = got.get(field_name)
    if not got:
        return "-"
    if field_name != "python":
        g = public(g)
    if not want:
        return f"{g}" if g else "missing"
    w = want.get(field_name) if field_name == "python" else public(want.get(field_name))
    if g is None and w is None:
        return "n/a"   # in neither image: deeplift uses TensorFlow, not torch
    if g == w:
        return f"{g} ✅"
    # a different version is not a failure (the smoke test decides): no ❌, only the reference's version
    return f"{g or 'missing'} (ref {w or 'none'})"


# ---------------------------------------------------------------- one repository

def pipeline_image(name: str, repo: Path, mode: str, skip_build: bool, result: Result) -> None:
    """Fills result.image / built / build_note / agent."""
    if mode == "template":
        tag = f"tml-eval/{name}:template"
        result.image = tag
        if skip_build:
            result.built = image_exists(tag)
            result.build_note = "reused" if result.built else "no image from an earlier run"
            return
        from src.docker.build import build_image
        from src.docker.generate import generate_dockerfile

        text, path, notes = generate_dockerfile(repo)
        print(f"--- {name}: generated {path}")
        for n in notes:
            print(f"    note: {n}")
        build = build_image(repo, text, tag=tag)
        result.built = build.success
        result.build_note = "built" if build.success else "build failed: " + (build.log_tail.strip().splitlines() or ["?"])[-1][:200]
        if not build.success:
            print(f"--- {name}: build failed, log: {build.log_path}")
        return

    # agent mode
    result.model = current_model()
    if skip_build:
        result.image = f"tml/{repo.name.lower()}:latest"
        result.built = image_exists(result.image)
        result.build_note = "reused" if result.built else "no image from an earlier run"
        return
    from scripts.run_agent import run_agent

    OUT.mkdir(parents=True, exist_ok=True)
    summary = run_agent(AGENT_PROMPT.format(repo=repo), log_path=str(OUT / f"{name}-agent-{_slug(result.model)}.log"))
    result.agent = {k: summary[k] for k in ("rounds", "seconds", "tools_used", "images_built", "crashed")}
    result.agent["builds"] = summary["tools_used"].get("build_image", 0)
    if summary["images_built"]:
        result.image = summary["images_built"][-1]
        result.built = image_exists(result.image)
        result.build_note = f"built in {result.agent['builds']} build attempt(s)"
    else:
        result.build_note = "the agent built no image" + (f" ({summary['crashed'][:120]})" if summary["crashed"] else "")


def _slug(text: str) -> str:
    return "".join(c if c.isalnum() or c in "-." else "_" for c in text) or "model"


def evaluate_one(name: str, url: str, commit: str, mode: str, skip_build: bool) -> Result:
    start = time.time()
    result = Result(name=name, mode=mode)
    print(f"\n=== {name}: {url} @ {commit[:7]} ({mode})")
    repo = clone(name, url, commit)
    try:
        pipeline_image(name, repo, mode, skip_build, result)
    except Exception as e:  # noqa: BLE001 - one repository's failure must not stop the others
        result.build_note = f"pipeline error: {type(e).__name__}: {e}"[:300]
    ref = f"tml-ref/{name}:latest"
    ref_packages = {}
    if image_exists(ref):
        result.reference_versions = probe_versions(ref)
        ref_packages = probe_packages(ref)
    if result.built:
        result.versions = probe_versions(result.image)
        if ref_packages:
            result.packages = compare_packages(probe_packages(result.image), ref_packages)
        print(f"--- {name}: smoke test in {result.image}")
        result.smoke_passed, result.smoke_tail = run_smoke(result.image, REFERENCES / name / "smoke.py")
        print(result.smoke_tail)
    result.seconds = round(time.time() - start, 1)
    return result


# ---------------------------------------------------------------- several at a time

class _ThreadOutput(io.TextIOBase):
    """Stands in for sys.stdout during --jobs: a worker thread that has a log file writes there, any other
    thread to the real stdout."""

    def __init__(self, real):
        super().__init__()
        self.real = real
        self.local = threading.local()

    def _target(self):
        return getattr(self.local, "stream", None) or self.real

    def writable(self) -> bool:
        return True

    def write(self, s: str) -> int:
        return self._target().write(s)

    def flush(self) -> None:
        self._target().flush()


def run_label(mode: str) -> str:
    """The run's part of the log file names: template, or agent-<model> (as in the agent transcripts)."""
    return "template" if mode == "template" else f"agent-{_slug(current_model())}"


def evaluate_parallel(names: list[str], repos: dict, mode: str, skip_build: bool, jobs: int) -> list[Result]:
    """evaluate_one for every name, `jobs` at a time, in threads: the work waits on docker and the LLM.
    Returns the results in the order of `names`."""
    global SMOKE_THREADS
    logs = OUT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    label = run_label(mode)
    if mode == "agent":
        # build the agent (and its one model and rate limiter) once, here, instead of in the first threads
        with contextlib.suppress(Exception):   # a missing API key is reported per repository, as without --jobs
            import src.agent  # noqa: F401
    real, router = sys.stdout, _ThreadOutput(sys.stdout)
    SMOKE_THREADS = max(1, (os.cpu_count() or 2) // jobs)

    def one(name: str) -> Result:
        with (logs / f"{name}-{label}.out").open("w") as log:
            router.local.stream = log
            try:
                return evaluate_one(name, *repos[name], mode=mode, skip_build=skip_build)
            except Exception as e:  # noqa: BLE001 - clone failures etc.: one repository must not stop the others
                print(f"evaluation error: {type(e).__name__}: {e}")
                return Result(name=name, mode=mode, model=current_model() if mode == "agent" else "",
                              build_note=f"evaluation error: {type(e).__name__}: {e}"[:300])
            finally:
                router.local.stream = None

    done: dict[str, Result] = {}
    print(f"{len(names)} repositories, {jobs} at a time ({SMOKE_THREADS} CPU threads per smoke test); "
          f"output in {logs}/<name>-{label}.out", flush=True)
    sys.stdout = router
    try:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            futures = [pool.submit(one, n) for n in names]
            try:
                for future in as_completed(futures):
                    r = future.result()
                    done[r.name] = r
                    smoke = "-" if r.smoke_passed is None else ("pass" if r.smoke_passed else "FAIL")
                    print(f"finished {r.name}: {'built' if r.built else 'not built'}, smoke {smoke} "
                          f"({r.seconds:.0f}s, {len(done)}/{len(names)})", file=real, flush=True)
            except KeyboardInterrupt:
                for f in futures:
                    f.cancel()
                print("stopping: no new repositories; waiting for the running ones", file=real, flush=True)
                raise
    finally:
        sys.stdout = real
        SMOKE_THREADS = None
    return [done[n] for n in names]


@contextlib.contextmanager
def results_lock():
    """Held while results.json is read, merged and written, so that two evaluate processes (two models in
    two terminals) cannot drop each other's rows."""
    import fcntl

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / ".results.lock").open("w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


# ---------------------------------------------------------------- report

def report(results: list[Result]) -> str:
    rows = ["| Repo | Mode | Builds | Python | torch | torchvision | Packages vs reference | Smoke test | Notes |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in results:
        smoke = "-" if r.smoke_passed is None else ("✅ pass" if r.smoke_passed else "❌ fail")
        note = r.build_note
        if r.smoke_passed is False and r.smoke_tail:
            note += "; smoke: " + r.smoke_tail.strip().splitlines()[-1][:120]
        rows.append(f"| {r.name} | {_run(r)} | {'✅' if r.built else '❌'} | "
                    f"{compare('python', r.versions, r.reference_versions)} | "
                    f"{compare('torch', r.versions, r.reference_versions)} | "
                    f"{compare('torchvision', r.versions, r.reference_versions)} | "
                    f"{packages_cell(r.packages)} | {smoke} | "
                    f"{note.replace('|', '/')} |")
    passed = sum(1 for r in results if r.smoke_passed)
    text = "\n".join(rows) + f"\n\n**{passed} of {len(results)}** pipeline images pass the reference smoke test.\n"
    runs: dict[str, list[Result]] = {}
    for r in results:
        runs.setdefault(_run(r), []).append(r)
    if len(runs) > 1:
        text += "\nPer run: " + ", ".join(f"{run} {sum(1 for r in rs if r.smoke_passed)}/{len(rs)}"
                                         for run, rs in runs.items()) + ".\n"
    text += ("\n✅ = same version as the hand-made reference. \"(ref X)\" = the pipeline installed another version "
             "than the reference; that is not a failure: the smoke test shows whether the code runs.\n")
    details, shown = [], {}
    for r in results:
        if not r.packages.get("reference"):
            continue
        # an agent that kept the template's Dockerfile has the same packages: say so, and still list them
        twin = next((label for label, (name, packages) in shown.items() if name == r.name and packages == r.packages), None)
        details.append(package_details(r, f", the same packages as {twin}" if twin else ""))
        if not twin:
            shown[_label(r)] = (r.name, r.packages)
    if details:
        text += "\n## Package differences from the reference image\n\n" + "\n".join(details)
    return text


def _run(r: Result) -> str:
    return f"{r.mode} ({r.model})" if r.model else r.mode


def _label(r: Result) -> str:
    return f"{r.name} / {_run(r)}"


def package_details(r: Result, note: str = "") -> str:
    c = r.packages
    lines = [f"**{_label(r)}**: {packages_cell(c)}{note}"]
    if c["different"]:
        lines.append("- different version (pipeline vs reference): "
                     + ", ".join(f"{n} {g} vs {w}" for n, (g, w) in sorted(c["different"].items())))
    if c["missing"]:
        lines.append("- in the reference, not in the pipeline image: " + ", ".join(c["missing"]))
    if c["extra"]:
        lines.append(f"- extra in the pipeline image: {len(c['extra'])} (" + ", ".join(c["extra"][:12])
                     + (", ..." if len(c["extra"]) > 12 else "") + ")")
    return "\n".join(lines) + "\n"


def packages_csv(results: list[Result]) -> str:
    """One line per (row, package): spreadsheet-ready validation data."""
    import csv
    import io
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["repo", "mode", "model", "package", "pipeline_version", "reference_version", "status"])
    for r in results:
        c = r.packages
        if not c.get("reference"):
            continue
        for n, v in sorted(c["same"].items()):
            w.writerow([r.name, r.mode, r.model, n, v, v, "same"])
        for n, (g, ref) in sorted(c["different"].items()):
            w.writerow([r.name, r.mode, r.model, n, g, ref, "different"])
        for n in c["missing"]:
            w.writerow([r.name, r.mode, r.model, n, "", "", "missing"])
        for n in c["extra"]:
            w.writerow([r.name, r.mode, r.model, n, "", "", "extra"])
    return buf.getvalue()


def merge(new: list[Result], path: Path) -> list[Result]:
    """Earlier rows from `path`, with each (name, mode, model) row of `new` replacing its old row."""
    old: list[Result] = []
    try:
        for row in json.loads(path.read_text()):
            old.append(Result(**{k: v for k, v in row.items() if k in Result.__dataclass_fields__}))
    except (OSError, ValueError, TypeError):
        pass
    for r in old + new:
        if r.mode == "agent" and not r.model:
            r.model = LEGACY_AGENT_MODEL
    replaced = {(r.name, r.mode, r.model) for r in new}
    kept = [r for r in old if (r.name, r.mode, r.model) not in replaced]
    order = {n: i for i, n in enumerate(read_repos())}
    # one repository's rows together: the template first, then each model
    return sorted(kept + new, key=lambda r: (order.get(r.name, 99), r.name, r.mode != "template", r.model))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("names", nargs="*", help="repositories from references/repos.txt (default: all)")
    p.add_argument("--agent", action="store_true", help="run the full agent instead of the template step")
    p.add_argument("--skip-build", action="store_true", help="score the image an earlier run built")
    p.add_argument("--clean", action="store_true", help="remove the pipeline images at the end")
    p.add_argument("--fresh", action="store_true", help="forget the results of earlier runs")
    p.add_argument("--model", default="", help="agent mode: the LLM to use (sets LLM_MODEL), e.g. qwen3.6:27b")
    p.add_argument("--provider", default="", help="agent mode: rcac, openai or anthropic (sets LLM_PROVIDER)")
    p.add_argument("--jobs", type=int, default=1,
                   help="evaluate this many repositories at the same time (default 1); "
                        "each one's output goes to runs/eval/logs/<name>-<mode>.out")
    args = p.parse_args(argv)
    if args.jobs < 1:
        p.error("--jobs must be 1 or more")

    repos = read_repos()
    names = args.names or list(repos)
    unknown = [n for n in names if n not in repos]
    if unknown:
        p.error(f"unknown repositories {unknown}; choose from {list(repos)}")
    mode = "agent" if args.agent else "template"
    if (args.model or args.provider) and not args.agent:
        p.error("--model and --provider choose the agent's LLM: use them with --agent")
    if args.provider:
        os.environ["LLM_PROVIDER"] = args.provider
    if args.model:
        os.environ["LLM_MODEL"] = args.model
    # without a daemon every image check says "missing": stop with the real reason instead
    if subprocess.run(["docker", "info"], capture_output=True).returncode != 0:
        print("Docker is not reachable: start Docker Desktop (or the Docker daemon), wait until it runs, "
              "and try again. Check with: docker version", file=sys.stderr)
        return 2

    if args.jobs > 1 and len(names) > 1:
        results = evaluate_parallel(names, repos, mode, args.skip_build, min(args.jobs, len(names)))
    else:
        results = [evaluate_one(n, *repos[n], mode=mode, skip_build=args.skip_build) for n in names]

    with results_lock():
        rows = merge(results, Path("/nonexistent") if args.fresh else OUT / "results.json")
        table = report(rows)
        stamp = time.strftime("%Y-%m-%d %H:%M")
        (OUT / "results.md").write_text(f"# Pipeline vs reference (updated {stamp})\n\n{table}")
        (OUT / "results.json").write_text(json.dumps([asdict(r) for r in rows], indent=1))
        (OUT / "packages.csv").write_text(packages_csv(rows))
    print("\nthis run:\n" + report(results))
    if len(rows) > len(results):
        print("all results so far:\n" + table)
    print(f"saved: {OUT / 'results.md'}, {OUT / 'results.json'}, {OUT / 'packages.csv'}")

    if args.clean:
        for r in results:
            if r.image and mode == "template":
                subprocess.run(["docker", "rmi", "-f", r.image], capture_output=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
