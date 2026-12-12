"""
CPU smoke test for the Optimized Pre-Processing (NIPS 2017) reference image. No GPU, no network.

    docker run --rm -i tml-ref/optimized_preprocessing python - < references/optimized_preprocessing/smoke.py

The repository is four Jupyter notebooks (Python 2) plus DTools2.py / DTools3.py, and it ships its
data (Adult, COMPAS) and the CSVs its experiments produced. The test copies Adult/ and compas/ to a
scratch directory and executes the notebooks there with Jupyter (nbconvert --execute):

    Adult/code/Generate_Adult_Data.ipynb   epsilon sweep with the default solver (ECOS), then the
                                           optimized randomized mapping and the classifier reports.
                                           Only the first of the 5 train/test splits (the loop is cut
                                           to df_list[:1]); one split takes about a minute.
    compas/code/Generate_Compas_Data.ipynb the same with the CBC solver (cylp), one split as in the repo
    */run_classifiers_preprocessed.ipynb   the classifiers on the shipped CSVs, and the AUC plot

After each Generate notebook it checks the method's guarantee on the result: for every outcome y,
P(y | group) / P(y | other group) <= 1 + epsilon after the transformation.

KNOWN REPO BUG: the run_classifiers notebooks import `DTools`, but the repository ships only
DTools2.py and DTools3.py. The reference image copies them to DTools.py. If an image lacks DTools.py,
the test reports it and makes the copy in its scratch directory.

This file runs under Python 2 and 3, so that a Python 3 image fails with a clear message: the
repository's code is Python 2 (print statements).

The real code, as the README says (Jupyter on port 8888; open Adult/code or compas/code):
    docker run --rm -p 8888:8888 tml-ref/optimized_preprocessing \
        jupyter notebook --ip 0.0.0.0 --no-browser --allow-root
"""
from __future__ import print_function

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

MARKERS = ("Adult/code/DTools3.py", "compas/code/DTools2.py")


def find_repo(markers, names):
    """The repository directory: the usual places first, then a shallow search of the file system."""
    candidates = [os.getcwd(), "/app", "/workspace", "/repo", "/code", "/src", "/project"]
    for n in names:
        candidates += ["/workspace/" + n, "/app/" + n, "/opt/" + n, "/" + n, "/root/" + n]
    for c in candidates:
        if all(os.path.exists(os.path.join(c, m)) for m in markers):
            return c
    skip = set(["proc", "sys", "dev", "usr", "lib", "lib32", "lib64", "bin", "sbin", "etc", "var", "run",
                "boot", "tmp", "snap", "srv", "media", "mnt"])
    for root, dirs, _ in os.walk("/"):
        if all(os.path.exists(os.path.join(root, m)) for m in markers):
            return root
        dirs[:] = [d for d in dirs if not d.startswith(".") and not (root == "/" and d in skip)
                   and d not in ("site-packages", "dist-packages", "node_modules")]
        if root.count(os.sep) >= 4:
            dirs[:] = []
    return None


def fail(message):
    print("FAIL: " + message)
    sys.exit(1)


START = time.time()


def done(message):
    global START
    print("%s (%.0fs)" % (message, time.time() - START))
    START = time.time()


REPO = find_repo(MARKERS, ("nips2017", "optimized_preprocessing"))
if REPO is None:
    fail("repository not found: no directory with %s" % " and ".join(MARKERS))
print("repository at", REPO)

if sys.version_info[0] != 2:
    fail("this image runs Python %d.%d, but the repository is Python 2 code (print statements in "
         "DTools2.py / DTools3.py; the notebooks' kernel is python2 2.7.13)" % sys.version_info[:2])

os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy  # noqa: E402
import sklearn  # noqa: E402
import cvxpy  # noqa: E402
import matplotlib  # noqa: E402
import seaborn  # noqa: E402,F401
import tqdm  # noqa: E402,F401

print("python", sys.version.split()[0], "| numpy", np.__version__, "| scipy", scipy.__version__,
      "| pandas", pd.__version__, "| scikit-learn", sklearn.__version__, "| cvxpy", cvxpy.__version__,
      "| matplotlib", matplotlib.__version__)

# ---------------------------------------------------------------- solvers

solvers = cvxpy.installed_solvers()
print("cvxpy solvers:", ", ".join(solvers))
try:
    import ecos  # noqa: F401
except Exception as e:  # noqa: BLE001
    fail("import ecos failed (%s: %s). cvxpy's default solver is ECOS, which the Adult notebook uses. "
         "A wheel built against a newer numpy fails like this: build ecos from source "
         "(pip install --no-binary ecos)" % (type(e).__name__, e))
if "ECOS" not in solvers:
    fail("cvxpy does not list ECOS, its default solver (the Adult notebook uses it)")
if "CBC" not in solvers:
    fail("cvxpy does not list CBC: the Compas notebook solves with solver='CBC' (needs cylp and COIN-OR CBC)")

from cvxpy import Bool, Maximize, Minimize, Problem, Variable, norm, sum_entries  # noqa: E402

x = Variable(3)
p = Problem(Minimize(norm(x - 1, 2)), [x >= 0, sum_entries(x) == 1])
p.solve()
assert p.status == "optimal" and abs(p.value - 2 / np.sqrt(3)) < 1e-4, (p.status, p.value)
b = Bool(3)
p = Problem(Maximize(sum_entries(b)), [sum_entries(b) <= 2])
p.solve(solver="CBC")
assert p.status == "optimal" and abs(p.value - 2) < 1e-6, (p.status, p.value)
done("solvers ok: ECOS (default) and CBC solve test problems")

# ---------------------------------------------------------------- Jupyter

try:
    out = subprocess.check_output([sys.executable, "-m", "jupyter", "kernelspec", "list"], stderr=subprocess.STDOUT)
except (OSError, subprocess.CalledProcessError) as e:
    fail("Jupyter is not usable (`python -m jupyter kernelspec list`: %s). The repository is notebooks, "
         "and its README lists Jupyter as a dependency" % getattr(e, "output", e))
if "python2" not in out.decode("utf-8", "replace"):
    fail("no python2 Jupyter kernel: the notebooks' kernel is python2. Kernels:\n" + out.decode("utf-8", "replace"))

work = tempfile.mkdtemp(prefix="nips2017-smoke-")
for d in ("Adult", "compas"):
    shutil.copytree(os.path.join(REPO, d), os.path.join(work, d))

for d, src in (("Adult", "DTools3.py"), ("compas", "DTools2.py")):
    code = os.path.join(work, d, "code")
    if os.path.exists(os.path.join(code, "DTools.py")):
        print("%s/code/DTools.py: present (the image provides it)" % d)
    else:
        print("%s/code: KNOWN REPO BUG: run_classifiers_preprocessed.ipynb imports DTools, the repository "
              "ships %s; copied in the scratch directory" % (d, src))
        shutil.copy(os.path.join(code, src), os.path.join(code, "DTools.py"))


def run_notebook(path, edits=(), extra_source=None, allow_errors=False):
    """Executes a copy of the notebook with Jupyter, in its own directory. Returns the executed notebook."""
    with open(path) as f:
        nb = json.load(f)
    for old, new in edits:
        hits = 0
        for cell in nb["cells"]:
            if cell["cell_type"] == "code" and old in "".join(cell["source"]):
                cell["source"] = "".join(cell["source"]).replace(old, new)
                hits += 1
        if hits != 1:
            fail("%s: expected one cell with %r, found %d (the notebook changed)" % (os.path.basename(path), old, hits))
    if extra_source:
        nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                            "source": extra_source})
    folder, name = os.path.split(path)
    smoke_nb = os.path.join(folder, "smoke_" + name)
    with open(smoke_nb, "w") as f:
        json.dump(nb, f)
    cmd = [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
           "--ExecutePreprocessor.timeout=1200", "--output", "executed_" + name, smoke_nb]
    if allow_errors:
        cmd.insert(-1, "--allow-errors")
    p = subprocess.Popen(cmd, cwd=folder, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    log = p.communicate()[0].decode("utf-8", "replace")
    if p.returncode != 0:
        print(log[-4000:])
        fail("%s did not run (nbconvert exit code %d)" % (name, p.returncode))
    with open(os.path.join(folder, "executed_" + name)) as f:
        return json.load(f)


def cell_text(nb, index):
    text = []
    for o in nb["cells"][index].get("outputs", []):
        text.append("".join(o.get("text", "")))
        if "data" in o:
            text.append("".join(o["data"].get("text/plain", "")))
    return "".join(text)


# Appended to the Generate notebooks: the result, as one JSON line. Python 2 code (the kernel is python2).
SUMMARY = r"""
import json as _json
_cols = D_features + X_features + Y_features
_v = DT.dfPyhgD.values
_ratio = max(_v[i, k] / _v[j, k] for i in range(_v.shape[0]) for j in range(_v.shape[0])
             for k in range(_v.shape[1]) if _v[j, k] > 0)
_orig = df_train.groupby(D_features)[Y_features[0]].mean().values
_orig_ratio = max(max(_orig) / min(_orig), max(1 - _orig) / min(1 - _orig))
_changed = (df_train_new[_cols].astype(str).values != df_train[_cols].astype(str).values).any(axis=1).mean()
print('SMOKE_SUMMARY ' + _json.dumps({'epsilon': float(epsilon), 'optimum': float(DT.optimum),
      'ratio_after': float(_ratio), 'ratio_before': float(_orig_ratio), 'changed': float(_changed),
      'n_train': len(df_train), 'n_test': len(df_test), 'n_test_new': len(df_test_new)}))
"""


def check_generate(label, nb, result_folder):
    line = [l for l in cell_text(nb, -1).splitlines() if l.startswith("SMOKE_SUMMARY ")]
    if not line:
        fail("%s: no summary line in the last cell" % label)
    s = json.loads(line[-1][len("SMOKE_SUMMARY "):])
    assert np.isfinite(s["optimum"]) and s["optimum"] >= -1e-6, s
    # the optimization's discrimination constraint: P(y|d) <= P(y|d') (1 + epsilon), up to solver tolerance
    assert s["ratio_after"] <= 1 + s["epsilon"] + 1e-3, s
    assert 0 < s["changed"] < 0.5 and s["n_test_new"] == s["n_test"], s
    for prefix in ("train_", "train_new_", "test_", "test_new_"):
        csv = os.path.join(result_folder, prefix + "0.csv")
        rows = len(pd.read_csv(csv))
        assert rows == (s["n_train"] if prefix.startswith("train") else s["n_test"]), (csv, rows)
    done("%s ok: discrimination ratio %.3f -> %.3f (bound 1 + epsilon = %.2f), %.1f%% of training records "
         "changed, objective %.4f, CSVs written" % (label, s["ratio_before"], s["ratio_after"], 1 + s["epsilon"],
                                                    100 * s["changed"], s["optimum"]))


# ---------------------------------------------------------------- Adult: optimization with ECOS

adult = run_notebook(os.path.join(work, "Adult", "code", "Generate_Adult_Data.ipynb"),
                     edits=[("for (df_train,df_test) in df_list:", "for (df_train,df_test) in df_list[:1]:")],
                     extra_source=SUMMARY)
check_generate("Generate_Adult_Data.ipynb (ECOS, split 1 of 5)", adult, os.path.join(work, "Adult", "experiment_data1"))

# ---------------------------------------------------------------- COMPAS: optimization with CBC

compas = run_notebook(os.path.join(work, "compas", "code", "Generate_Compas_Data.ipynb"), extra_source=SUMMARY)
check_generate("Generate_Compas_Data.ipynb (CBC)", compas, os.path.join(work, "compas", "experiment_data3"))

# ---------------------------------------------------------------- classifiers on the shipped CSVs

# Appended to run_classifiers_preprocessed.ipynb: the paper's comparison with the notebook's own
# functions, logistic regression on the 5 shipped splits (experiment_data2). Python 2 code.
CLASSIFIERS = r"""
import json as _json
_res = {}
for _name, _run in (
        ('original', lambda: RunPlainLRClassifier(TrainList, TestList, D_features, X_features, Y_features)),
        ('dropping D', lambda: RunLRWithoutDClassifier(TrainList, TestList, D_features, X_features, Y_features)),
        ('transformed', lambda: RunLRClassifier(TrainList, TestList, TrainNewList, TestNewList,
                                                D_features, X_features, Y_features))):
    _auc, _preds = _run()
    _res[_name] = {'auc': float(np.mean(_auc)), 'disc': float(np.mean(ComputeDiscrimination(_preds, D_features)))}
print('SMOKE_SUMMARY ' + _json.dumps(_res))
"""

for d in ("Adult", "compas"):
    nb = run_notebook(os.path.join(work, d, "code", "run_classifiers_preprocessed.ipynb"),
                      extra_source=CLASSIFIERS, allow_errors=True)
    errors = [(i, o.get("ename"), o.get("evalue")) for i, c in enumerate(nb["cells"])
              for o in c.get("outputs", []) if o.get("output_type") == "error"]
    plot_cell = [i for i, c in enumerate(nb["cells"]) if "errorbar" in "".join(c.get("source", ""))]
    other = [e for e in errors if e[0] not in plot_cell]
    if other:
        fail("%s run_classifiers_preprocessed.ipynb: cell %d raised %s: %s" % ((d,) + other[0]))
    line = [l for l in cell_text(nb, -1).splitlines() if l.startswith("SMOKE_SUMMARY ")]
    if not line:
        fail("%s run_classifiers_preprocessed.ipynb: no summary line in the last cell" % d)
    s = json.loads(line[-1][len("SMOKE_SUMMARY "):])
    for name, r in sorted(s.items()):
        assert 0.5 < r["auc"] <= 1 and np.isfinite(r["disc"]), (name, r)
    done("%s run_classifiers_preprocessed.ipynb ok: logistic regression on the 5 shipped splits, AUC / "
         "discrimination: %s" % (d, ", ".join("%s %.3f / %.3f" % (n, s[n]["auc"], s[n]["disc"])
                                               for n in ("original", "dropping D", "transformed"))))
    # The plot cell uses results the notebook never computes (RF_mean1, LRdisc_mean2, ...): the run lines
    # that would make them are commented out, so the plot only works in the authors' kernel session.
    plot_errors = [e for e in errors if e[0] in plot_cell]
    if plot_errors and plot_errors[0][1] == "NameError":
        print("%s run_classifiers_preprocessed.ipynb, plot cell: KNOWN REPO BUG: NameError: %s"
              % (d, plot_errors[0][2]))
    elif plot_errors:
        fail("%s run_classifiers_preprocessed.ipynb, plot cell: %s: %s (expected the known NameError)"
             % (d, plot_errors[0][1], plot_errors[0][2]))
    else:
        print("%s run_classifiers_preprocessed.ipynb, plot cell: ran (the repository may have been fixed)" % d)

print("SMOKE OK")
