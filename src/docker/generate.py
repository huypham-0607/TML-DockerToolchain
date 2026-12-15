"""
    Dockerization - generate_dockerfile

    Turns the inspection profile (sections A-D) into a starter Dockerfile from one template.
    The LLM can edit the result before / after calling build_image.

    PyTorch packages (torch, torchvision, torchaudio) are installed from the PyTorch index, in the
    build that fits this machine:
      - CPU build when Docker cannot give containers an NVIDIA GPU, CUDA build when it can
        (TML_TORCH_BUILD=cpu|cuda|auto overrides; default auto);
      - a pin with a local version (torch==1.13.1+cu116) is installed as torch==1.13.1 from the
        matching index: "+cuNNN" builds exist only there, so a plain `pip install` fails;
      - those lines are filtered out of requirements files before `pip install -r`, and every later
        install runs with the installed versions as pip constraints, so nothing replaces that build.

    CLI:
      uv run python -m src.docker.generate /tmp/augmix
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

from ..repo.inspect import inspect_repository
from .build import RUNS_DIR

DEFAULT_PYTHON = "3.10"
FRAMEWORKS = ("torch", "torchvision", "torchaudio", "tensorflow", "jax", "jaxlib")
TORCH_FAMILY = ("torch", "torchvision", "torchaudio")

PYTORCH_INDEX = "https://download.pytorch.org/whl"
PYPI = "https://pypi.org/simple"
TORCH_BUILD_ENV = "TML_TORCH_BUILD"
TORCH_CONSTRAINTS = "/tmp/torch-constraints.txt"   # the torch-family versions installed first
FRAMEWORK_CONSTRAINTS = "/tmp/framework-constraints.txt"   # tensorflow and the companions pinned with it

# Installed first in every image: research code and its older dependencies often import
# pkg_resources, which setuptools 81 removed (pkg_resources.packaging went in 70). The Adversarial
# Robustness Toolbox 1.17 (UAP) fails at import without it.
SETUPTOOLS_PIN = "setuptools<70"

# Import name -> pip name, where they differ (imports not listed here are installed under their own name)
IMPORT_TO_PIP = {
    "PIL": "Pillow", "sklearn": "scikit-learn", "cv2": "opencv-python-headless", "yaml": "PyYAML",
    "skimage": "scikit-image", "bs4": "beautifulsoup4", "attr": "attrs", "dateutil": "python-dateutil",
    "Crypto": "pycryptodome", "art": "adversarial-robustness-toolbox", "tensorboardX": "tensorboardX",
    "google": "protobuf", "dotenv": "python-dotenv", "jwt": "PyJWT", "serial": "pyserial", "magic": "python-magic",
    "Levenshtein": "python-Levenshtein", "fitz": "PyMuPDF", "docx": "python-docx", "lightgbm": "lightgbm",
    "pytorch_lightning": "pytorch-lightning", "timm": "timm", "einops": "einops", "keras": "keras",
}
# Imports that are never installed from a guess: torch-family packages come from the PyTorch index,
# and these are not on PyPI under that name or need a manual setup
NOT_GUESSED = set(TORCH_FAMILY) | {"apex", "mpi4py", "horovod", "IPython", "pkg_resources", "setuptools", "distutils"}


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def guessed_packages(imports: list[str], declared: dict[str, str | None]) -> list[str]:
    """pip names for third-party imports that no dependency file declares."""
    have = {_norm(n) for n in declared}
    out = []
    for module in imports:
        if module in NOT_GUESSED:
            continue
        pip_name = IMPORT_TO_PIP.get(module, module)
        if _norm(pip_name) not in have and _norm(module) not in have and pip_name not in out:
            out.append(pip_name)
    return out


# torch major.minor -> (torchvision, torchaudio) major.minor released with it
TORCH_COMPANIONS = {
    "1.4": ("0.5", "0.4"), "1.5": ("0.6", "0.5"), "1.6": ("0.7", "0.6"), "1.7": ("0.8", "0.7"),
    "1.8": ("0.9", "0.8"), "1.9": ("0.10", "0.9"), "1.10": ("0.11", "0.10"), "1.11": ("0.12", "0.11"),
    "1.12": ("0.13", "0.12"), "1.13": ("0.14", "0.13"), "2.0": ("0.15", "2.0"), "2.1": ("0.16", "2.1"),
    "2.2": ("0.17", "2.2"), "2.3": ("0.18", "2.3"), "2.4": ("0.19", "2.4"), "2.5": ("0.20", "2.5"),
    "2.6": ("0.21", "2.6"), "2.7": ("0.22", "2.7"), "2.8": ("0.23", "2.8"),
}


def fix_companions(torch_pins: list[str]) -> tuple[list[str], list[str]]:
    """Re-pins torchvision / torchaudio that do not match the pinned torch. Returns (pins, notes).

    Each torch release works with one torchvision / torchaudio release; pip cannot install a
    mismatched pair (torch==2.2.0 with torchvision==0.16.0 needs torch 2.1).
    """
    pins = {p.split("==")[0]: (p.split("==")[1] if "==" in p else None) for p in torch_pins}
    mm = _major_minor(pins.get("torch"))
    if mm not in TORCH_COMPANIONS:
        return torch_pins, []
    notes = []
    for name, want in zip(("torchvision", "torchaudio"), TORCH_COMPANIONS[mm]):
        have = pins.get(name)
        if have and _major_minor(have) != want:
            pins[name] = f"{want}.*"
            notes.append(f"{name}=={have} does not work with torch=={pins['torch']}: changed to {name}=={want}.*")
    return [f"{n}=={v}" if v else n for n, v in pins.items()], notes


# Python versions whose last python:<ver>-slim images are on Debian releases that may have moved from
# deb.debian.org to archive.debian.org (2.7: Debian 10 "buster"), where `apt-get update` gets 404.
# For these, a failed update retries with the archive: the sed also turns deb.debian.org/debian-security
# into the archive, and drops the -updates suites, which the archive does not carry for every release.
ARCHIVED_DEBIAN_PYTHON = {"2.7", "3.5", "3.6"}
ARCHIVE_SOURCES_SED = ("sed -i -e 's|http://deb.debian.org/debian|http://archive.debian.org/debian|' "
                       "-e 's|http://security.debian.org/debian-security|http://archive.debian.org/debian-security|' "
                       "-e '/-updates/d' /etc/apt/sources.list")

# Standard-library modules that need an OS package on python:<ver>-slim (Debian) images
STDLIB_OS_PACKAGES = {"tkinter": "libtk8.6", "_tkinter": "libtk8.6", "turtle": "libtk8.6"}

# Two pip packages that install the same top-level module: the second one listed is dropped
# (the first is what the code means). `art` (ASCII art) and the Adversarial Robustness Toolbox
# both install `art`; code that pins both means the toolbox (UAP).
MODULE_CLASHES = [("adversarial-robustness-toolbox", "art")]

# A requirements line that needs the repository's files (includes, editable or local installs):
# such a file is installed after COPY . instead of before it
NEEDS_SOURCE_RE = re.compile(r"^\s*(-r|--requirement|-c|--constraint|-e|--editable|\.|/|file:)", re.I)


def _vkey(v: str | None) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", v or "")[:4])


def clean_requirements(text: str) -> tuple[list[str] | None, list[str]]:
    """Removes duplicate pins of one package (keeps the highest version) and the second package
    of a MODULE_CLASHES pair. Returns (the cleaned lines, notes), or (None, []) if nothing changed.

    pip refuses a file that pins one package twice with different versions (UAP: Pillow==10.1.0 and
    Pillow==10.2.0), so the whole install fails.
    """
    from ..repo.dependencies import parse_requirement

    lines = text.splitlines()
    by_name: dict[str, list[tuple[int, str | None]]] = {}
    for i, line in enumerate(lines):
        dep = parse_requirement(line)
        if dep and not dep.url:
            by_name.setdefault(_norm(dep.name), []).append((i, dep.version))
    drop: set[int] = set()
    notes: list[str] = []
    for name, entries in by_name.items():
        if len(entries) > 1:
            keep = max(entries, key=lambda e: (_vkey(e[1]), e[0]))
            drop |= {i for i, _ in entries if i != keep[0]}
            versions = ", ".join(v or "any" for _, v in entries)
            notes.append(f"{name} is listed {len(entries)} times ({versions}): kept {keep[1] or 'the last one'}")
    for first, second in MODULE_CLASHES:
        if first in by_name and second in by_name:
            drop |= {i for i, _ in by_name[second]}
            notes.append(f"{first} and {second} both install the module `{second.replace('-', '_')}`: "
                         f"dropped {second}, kept {first}")
    if not drop:
        return None, []
    return [line for i, line in enumerate(lines) if i not in drop], notes


def _sh_quote(text: str) -> str:
    return "'" + text.replace("'", "'\\''") + "'"


# Environment field whose resolved version (section D: config, docs, compatibility tables) is used
# for a framework that the dependency files list without an exact pin
RESOLVED_FIELD = {"torch": "torch", "tensorflow": "tensorflow", "jax": "jax"}


def resolved_version(name: str, env, deps) -> str | None:
    """The version section D resolved for framework `name`, if every declared range allows it.

    deeplift: setup.py says tensorflow>=1.7 and the README "tested with tensorflow 1.14.0". Unpinned,
    pip installs the newest TensorFlow for the image's Python (2.11 on 3.7), which the code cannot use.
    """
    from ..repo.environment import satisfies

    fld = RESOLVED_FIELD.get(name)
    value = env.resolved[fld].value if fld and fld in env.resolved else None
    if not value:
        return None
    specs = [d.spec for d in deps.get(name) if d.spec]
    return value if all(satisfies(value, spec) for spec in specs) else None


# tensorflow major.minor -> the standalone keras releases that work with it. Before TensorFlow 2.6
# declared keras itself, `pip install keras` took the newest keras, which needs the newest TensorFlow.
# Keras 2.3.0 was the last multi-backend release, for TensorFlow 1.14, 1.15 and 2.0; 2.2.4 is what
# TensorFlow 1.14 code was usually written for (deeplift: "tested with Keras 2.2.4 & tensorflow 1.14.0").
TF_KERAS = {"1.14": ">=2.2.4,<2.4", "1.15": ">=2.2.4,<2.4", "2.0": ">=2.3.0,<2.4"}


def doc_versions(root: Path, doc_files: list[str], package: str) -> list[str]:
    """Versions of `package` named in the documentation: "Keras 2.2.4", "keras==2.2.4"."""
    rx = re.compile(rf"\b{re.escape(package)}\s*(?:version\s*)?(?:==|=|:|v)?\s*(\d+\.\d+(?:\.\d+)?)\b", re.I)
    found: list[str] = []
    for rel in doc_files:
        try:
            text = (root / rel).read_text(errors="replace")
        except OSError:
            continue
        found += [v for v in rx.findall(text) if v not in found]
    return found


def tensorflow_companions(tf_version: str, packages: dict[str, str | None], imports: list[str],
                          docs: list[str]) -> tuple[list[str], list[str]]:
    """Pins installed with an old TensorFlow, so that pip does not pair it with newer packages it
    cannot import or use. Returns (pins, notes). A version the repository pins itself is kept.

    Each rule was checked on TensorFlow 1.14 (deeplift):
      protobuf<3.20  TensorFlow before 2.9 does not import with protobuf 4 ("Descriptors cannot be
                     created directly"); 2.9 and later declare the cap themselves.
      h5py<3         keras.models.load_model fails with h5py 3 in Keras before 2.4 and TensorFlow
                     before 2.4 ("'str' object has no attribute 'decode'").
      keras          standalone keras that matches TensorFlow (TF_KERAS), when the code imports keras;
                     a version named in the documentation is used if it is in that range.
    """
    from ..repo.environment import satisfies, _vtuple

    v = _vtuple(tf_version)
    pins, notes = [], []
    if v < (2, 9) and not packages.get("protobuf"):
        pins.append("protobuf<3.20")
        notes.append(f"protobuf<3.20: tensorflow {tf_version} does not import with protobuf 4")
    if v < (2, 4) and not packages.get("h5py"):
        pins.append("h5py<3")
        notes.append(f"h5py<3: Keras with tensorflow {tf_version} cannot load saved models with h5py 3")
    keras_range = TF_KERAS.get(_major_minor(tf_version))
    if keras_range and ("keras" in imports or "keras" in packages) and not packages.get("keras"):
        stated = [d for d in docs if satisfies(d, keras_range)]
        if stated:
            pins.append(f"keras=={max(stated, key=_vtuple)}")
            notes.append(f"keras=={max(stated, key=_vtuple)}: named in the documentation, works with tensorflow {tf_version}")
        else:
            pins.append(f"keras{keras_range}")
            notes.append(f"keras{keras_range}: the standalone keras releases for tensorflow {tf_version} "
                         "(unpinned, pip installs a keras that needs the newest TensorFlow)")
    return pins, notes


def _old_torch(torch_pins: list[str]) -> bool:
    """True if torch is pinned below 2.3: those builds break with numpy 2."""
    for pin in torch_pins:
        if pin.startswith("torch==") and (m := re.match(r"(\d+)\.(\d+)", pin.split("==")[1])):
            return (int(m.group(1)), int(m.group(2))) < (2, 3)
    return False


# A requirements line that pins (or names) a torch-family package: "torch==1.13.1+cu116", "torchvision>=0.8"
TORCH_LINE_RE = r"^\s*(torch|torchvision|torchaudio)\s*($|[=<>!~;\[])"


def _major_minor(v: str | None) -> str | None:
    return ".".join(v.split(".")[:2]) if v else None


def _split_local(version: str | None) -> tuple[str | None, str | None]:
    """"1.13.1+cu116" -> ("1.13.1", "cu116"); "2.0.1" -> ("2.0.1", None)."""
    if not version:
        return None, None
    public, _, local = version.partition("+")
    return public, (local or None)


def host_gpu_usable() -> bool:
    """True if Docker on this machine can give a container an NVIDIA GPU.

    Uses the outcome remembered by src.lifecycle.client when there is one. Otherwise, if the daemon
    lists a GPU, tries one real attach with an image that is already on this machine. Any problem
    (no Docker, no image to probe with) counts as no GPU: the CPU build works everywhere.
    """
    try:
        from ..lifecycle import client

        info = client.get_client().info()
        if not client.gpu_claimed(info):
            return False
        if client.gpu_attach_known(info):
            return not client.gpu_attach_failed(info)
        images = [t for img in client.get_client().images.list() for t in (img.tags or [])]
        return bool(images) and client.probe_gpu_attach(images[0], info)
    except Exception:  # noqa: BLE001 - best effort: unknown means CPU
        return False


def choose_torch_build(requested: str | None = None) -> str:
    """"cpu" or "cuda": the argument, else $TML_TORCH_BUILD, else what this machine can run."""
    want = (requested or os.environ.get(TORCH_BUILD_ENV) or "auto").lower()
    if want not in ("cpu", "cuda", "auto"):
        raise ValueError(f"{TORCH_BUILD_ENV} must be cpu, cuda or auto, not {want!r}")
    if want == "auto":
        return "cuda" if host_gpu_usable() else "cpu"
    return want


def torch_index(build: str, local_tags: list[str], cuda_version: str | None) -> str | None:
    """The index URL to install torch-family packages from; None means PyPI as-is.

    cpu: the CPU index. cuda: the index named by a pin's "+cuNNN", else the repository's CUDA
    version (11.6 -> cu116), else PyPI, whose default builds include CUDA.
    """
    if build == "cpu":
        return f"{PYTORCH_INDEX}/cpu"
    tag = next((t for t in local_tags if re.fullmatch(r"cu\d+", t)), None)
    if not tag and cuda_version and (m := re.match(r"(\d+)\.(\d+)", cuda_version)):
        tag = f"cu{m.group(1)}{m.group(2)}"
    return f"{PYTORCH_INDEX}/{tag}" if tag else None


def generate_dockerfile(repo_path: str | Path, torch_build: str | None = None) -> tuple[str, Path, list[str]]:
    """Returns (dockerfile_text, saved_path, notes).

    Args:
        repo_path: the repository root.
        torch_build: "cpu", "cuda" or "auto" (default: $TML_TORCH_BUILD, else auto).
    """
    profile = inspect_repository(repo_path)
    root = Path(profile.root)
    deps, env = profile.dependencies, profile.environment
    notes: list[str] = []

    py = _major_minor(env.resolved["python"].value) or DEFAULT_PYTHON
    if not env.resolved["python"].value:
        notes.append(f"Python version not found; defaulting to {DEFAULT_PYTHON}")

    packages = deps.packages()
    # a framework listed without an exact pin (or only imported) gets the version section D resolved
    # from the documentation and compatibility tables, when the declared range allows it
    for name in RESOLVED_FIELD:
        if (name in packages or name in env.imports) and not packages.get(name):
            if version := resolved_version(name, env, deps):
                packages[name] = version
                notes.append(f"{name}=={version}: the dependency files do not pin {name}; "
                             f"version from {', '.join(env.resolved[RESOLVED_FIELD[name]].sources) or 'the documentation'}")
    torch_pins, local_tags, other_pins = [], [], []
    for name, version in packages.items():
        if name in TORCH_FAMILY:
            public, local = _split_local(version)
            torch_pins.append(f"{name}=={public}" if public else name)
            if local:
                local_tags.append(local)
        elif name in FRAMEWORKS:
            other_pins.append(f"{name}=={version}" if version else name)
    # imported but not declared anywhere (repositories without a requirements file): install unpinned
    for name in TORCH_FAMILY:
        if name in env.imports and name not in packages:
            torch_pins.append(name)
    torch_pins.sort(key=lambda pin: TORCH_FAMILY.index(pin.split("==")[0]))
    torch_pins, companion_notes = fix_companions(torch_pins)
    notes += companion_notes
    tf_pin = next((p for p in other_pins if p.startswith("tensorflow==")), None)
    tf_companions: list[str] = []
    if tf_pin:
        docs = doc_versions(root, profile.documentation.doc_files, "keras")
        tf_companions, tf_notes = tensorflow_companions(tf_pin.split("==")[1], packages, env.imports, docs)
        notes += tf_notes
    # packages pinned with a framework are not guessed again (keras)
    guessed = guessed_packages(env.imports, {**packages, **{re.split(r"[=<>!~]", p)[0]: None for p in tf_companions}})

    reqs = [f for f in deps.files if Path(f).name == "requirements.txt"]
    installable = (root / "setup.py").is_file() or (root / "pyproject.toml").is_file()

    os_packages = ["build-essential", "git"]
    for module in env.stdlib_imports:
        if (pkg := STDLIB_OS_PACKAGES.get(module)) and pkg not in os_packages:
            os_packages.append(pkg)
            notes.append(f"the code imports {module}, which needs {pkg} on a slim image: added to apt-get")
    env_vars = "PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 DEBIAN_FRONTEND=noninteractive"
    if "wandb" in env.imports:
        env_vars += " WANDB_MODE=disabled"
        notes.append("the code uses wandb: WANDB_MODE=disabled so that scripts run without a wandb login "
                     "(set WANDB_MODE=online at run time to log)")

    apt_update = "apt-get update"
    if py in ARCHIVED_DEBIAN_PYTHON:
        apt_update = f"(apt-get update || ({ARCHIVE_SOURCES_SED} && apt-get -o Acquire::Check-Valid-Until=false update))"
        notes.append(f"python:{py}-slim is on an old Debian release: if apt-get update fails, the package "
                     "sources are switched to archive.debian.org")
    lines = [
        f"FROM python:{py}-slim",
        f"ENV {env_vars}",
        f"RUN {apt_update} && apt-get install -y --no-install-recommends {' '.join(os_packages)} \\",
        "    && rm -rf /var/lib/apt/lists/*",
        "WORKDIR /workspace",
    ]

    lines.append(f'RUN pip install "{SETUPTOOLS_PIN}"')
    notes.append(f"{SETUPTOOLS_PIN}: older code and packages import pkg_resources, which newer setuptools removed")

    # Frameworks first, in their own layers (largest downloads, cached across rebuilds)
    if torch_pins:
        build = choose_torch_build(torch_build)
        index = torch_index(build, local_tags, env.resolved["cuda"].value)
        if _old_torch(torch_pins) and not packages.get("numpy"):
            torch_pins.append("numpy<2")
            notes.append("numpy<2: torch below 2.3 does not work with numpy 2")
        quoted = " ".join(f'"{p}"' for p in torch_pins)
        if index:
            lines.append(f"RUN pip install --index-url {index} --extra-index-url {PYPI} {quoted}")
        else:
            lines.append(f"RUN pip install {quoted}")
        # later installs must keep this torch: without a constraint, a package that asks for another
        # torch version would make pip replace it (for example with the multi-GB CUDA build from PyPI)
        lines.append(f"RUN pip freeze | grep -iE '^(torch|torchvision|torchaudio)==' > {TORCH_CONSTRAINTS}")
        if build == "cpu":
            notes.append(f"torch: CPU build ({PYTORCH_INDEX}/cpu). Docker on this machine cannot attach an NVIDIA GPU, "
                         f"or {TORCH_BUILD_ENV}=cpu. On a GPU host, use the CUDA index instead "
                         f"(for example {PYTORCH_INDEX}/cu118)")
        else:
            notes.append(f"torch: CUDA build from {index or 'PyPI (default CUDA build)'}")
        if local_tags:
            notes.append(f"requirements pin local versions ({', '.join(sorted(set(local_tags)))}) that exist only on "
                         "the PyTorch index: installed without the suffix from the index above, and filtered out "
                         "of requirements files")
    if other_pins:
        lines.append("RUN pip install " + " ".join(f'"{p}"' for p in other_pins + tf_companions))
    if tf_companions:
        # like torch: later installs (requirements, guessed imports, the repository) must keep these
        names = "|".join(["tensorflow"] + [re.split(r"[=<>!~]", p)[0] for p in tf_companions])
        lines.append(f"RUN pip freeze | grep -iE '^({names})==' > {FRAMEWORK_CONSTRAINTS}")

    # Requirements files are installed BEFORE the repository is copied in, when they do not refer to
    # its files: then a rebuild after a change to a later line reuses the cached install layers.
    constraint = (f" -c {TORCH_CONSTRAINTS}" if torch_pins else "") + (f" -c {FRAMEWORK_CONSTRAINTS}" if tf_companions else "")
    early, late = [], []
    for i, r in enumerate(reqs):
        try:
            text = (root / r).read_text(errors="replace")
        except OSError:
            text = ""
        cleaned, clean_notes = clean_requirements(text)
        notes += [f"{r}: {n}" for n in clean_notes]
        source = f"/tmp/requirements-src-{i}.txt"
        if cleaned is not None:
            # write the cleaned file into the image (it is shown here, so it can be reviewed and edited)
            get = "RUN printf '%s\\n' " + " ".join(_sh_quote(x) for x in cleaned if x.strip()) + f" > {source}"
        else:
            get = f"COPY {r} {source}"
        filtered = f"/tmp/requirements-{i}.txt"
        if torch_pins:
            install = f"RUN grep -viE '{TORCH_LINE_RE}' {source} > {filtered}; pip install -r {filtered}{constraint}"
        else:
            install = f"RUN pip install -r {source}{constraint}"
        needs_source = any(NEEDS_SOURCE_RE.match(x) for x in (cleaned or text.splitlines()))
        if needs_source:
            # includes and local paths resolve against the repository: install from its own copy
            late.append(install.replace(source, r) if cleaned is None else install)
        else:
            early += [get, install]
    lines += early
    if guessed:
        # one at a time and never fatal: a wrong guess must not break the build
        names = " ".join(guessed)
        lines.append(f'RUN for p in {names}; do pip install "$p"{constraint} || echo "could not install $p (guessed from imports)"; done')
        notes.append(f"installed from imports that no dependency file declares (unpinned, best effort): {names}. "
                     "Pin them, or remove any that are not real dependencies")
    # torch 2.6 changed torch.load's default to weights_only=True, which refuses whole saved models and
    # other pickled objects (ProtoPNet: torch.save(model), then torch.load(path)). Code that relies on the
    # old default gets it back when the image has torch 2.6 or later, or an unpinned (newest) torch.
    # Set after the installs, so that adding it does not invalidate their cached layers.
    torch_pin = next((p.split("==")[1] for p in torch_pins if p.startswith("torch==")), None)
    if torch_pins and env.torch_load_calls and (torch_pin is None or _vkey(torch_pin) >= (2, 6)):
        lines.append("ENV TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1")
        where = ", ".join(env.torch_load_calls[:3]) + (" ..." if len(env.torch_load_calls) > 3 else "")
        notes.append(f"TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1: the code calls torch.load without weights_only ({where}), "
                     f"and torch {torch_pin or 'unpinned (the newest)'} loads only weights by default since 2.6, so "
                     "whole saved models fail to load. This restores the old default: load only files you trust")
    if env.self_package:
        # the code imports the repository as a package (UAP: from uap.train.model_structure import ...):
        # it must sit in a directory of that name, with its parent (and itself, for top-level imports
        # from subfolders) on PYTHONPATH
        pkg_dir = f"/workspace/{env.self_package}"
        lines += [f"COPY . {pkg_dir}", f"WORKDIR {pkg_dir}", f"ENV PYTHONPATH=/workspace:{pkg_dir}"]
        notes.append(f"the code imports the repository itself as the package `{env.self_package}`: copied to "
                     f"{pkg_dir}, with /workspace and {pkg_dir} on PYTHONPATH")
    else:
        lines.append("COPY . /workspace")
    lines += late
    if installable:
        lines.append("RUN pip install -e .")
    lines.append('CMD ["bash"]')

    gpu = env.gpu
    if gpu.gpu_required:
        where = ", ".join(gpu.hardcoded_cuda[:3]) + (" ..." if len(gpu.hardcoded_cuda) > 3 else "")
        notes.append(f"code calls CUDA without checking for a GPU ({where}): that code needs an NVIDIA GPU "
                     "(run the container with --gpus all on a GPU host); the rest may run on CPU")
    elif gpu.uses_cuda:
        notes.append("code uses a GPU when one is available and falls back to CPU")
    if gpu.needs_nvcc:
        notes.append("repo compiles CUDA code: base image likely needs to be nvidia/cuda:<ver>-devel")
    docker_cfg = profile.structure.docker
    if docker_cfg.present:
        files = [d.path for d in docker_cfg.dockerfiles] + docker_cfg.compose
        notes.append(f"repo ships its own Docker config {files}: read it and try it first; this template ignores it")

    text = "\n".join(lines) + "\n"
    out = RUNS_DIR / root.name
    out.mkdir(parents=True, exist_ok=True)
    path = out / "Dockerfile"
    path.write_text(text)
    return text, path, notes


if __name__ == "__main__":
    text, path, notes = generate_dockerfile(sys.argv[1] if len(sys.argv) > 1 else ".")
    print(text)
    for n in notes:
        print("# note:", n)
    print("# saved to", path)
