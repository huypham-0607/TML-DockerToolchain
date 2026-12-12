"""
CPU smoke test for the Spectral Signatures (backdoor_data_poisoning, NeurIPS 2018) reference image.
No GPU, no dataset, no network.

    docker run --rm -i tml-ref/spectral_signatures python - < references/spectral_signatures/smoke.py

The repository is TensorFlow 1 code (tf.contrib.slim, tf.Session, tf.placeholder) that reads the
CIFAR-10 python batches from config.json's cifar10_path. The test writes RANDOM stand-ins in that
format (5 x 10,000 training images, as dataset_input.py requires), with few images of the target
class so that the detection step stays short, and a small config (30 training steps). Then it runs
the repository's pipeline as its README describes, each script as its own process, in a scratch
directory:

    train.py          poisons the training set (pixel trigger on clean_label images, relabeled
                      target_label) and trains the ResNet, writing checkpoints
    eval.py           natural and poisoned test accuracy of the latest checkpoint
    compute_corr.py   the spectral signature: SVD of the target class's representations, scores,
                      and removed_inds.npy with the examples it flags
    train.py again    retrains without the flagged examples; its count of poisoned examples left
                      must equal the count compute_corr.py reports

It also checks dataset_input.poison() for the three trigger shapes (pixel, pattern, ell).
train_and_compute_corr.py only runs `python train.py` and then `python compute_corr.py`.

With the real data (CIFAR-10 python version from https://www.cs.toronto.edu/~kriz/cifar.html,
unpacked to ./cifar10; config.json reads /scratch/datasets/cifar10):
    docker run --rm --gpus all -v "$PWD/cifar10:/scratch/datasets/cifar10" -v "$PWD/output:/app/output" \
        tml-ref/spectral_signatures bash -c "python train.py && python compute_corr.py"
"""
import json
import os
import pickle
import subprocess
import sys
import tempfile
import time

MARKERS = ("train.py", "compute_corr.py", "dataset_input.py", "resnet.py", "config.json")


def find_repo(markers, names):
    """The repository directory: the usual places first, then a shallow search of the file system."""
    candidates = [os.getcwd(), "/app", "/workspace", "/repo", "/code", "/src", "/project"]
    for n in names:
        candidates += ["/workspace/" + n, "/app/" + n, "/opt/" + n, "/" + n, "/root/" + n]
    for c in candidates:
        if all(os.path.exists(os.path.join(c, m)) for m in markers):
            return c
    skip = {"proc", "sys", "dev", "usr", "lib", "lib32", "lib64", "bin", "sbin", "etc", "var", "run",
            "boot", "tmp", "snap", "srv", "media", "mnt"}
    for root, dirs, _ in os.walk("/"):
        if all(os.path.exists(os.path.join(root, m)) for m in markers):
            return root
        dirs[:] = [d for d in dirs if not d.startswith(".") and not (root == "/" and d in skip)
                   and d not in ("site-packages", "dist-packages", "node_modules")]
        if root.count(os.sep) >= 4:
            dirs[:] = []
    return None


REPO = find_repo(MARKERS, ("backdoor_data_poisoning", "spectral_signatures"))
if REPO is None:
    sys.exit("FAIL: repository not found: no directory with " + ", ".join(MARKERS))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
sys.path.insert(0, REPO)

import numpy as np  # noqa: E402
import scipy  # noqa: E402
import tqdm  # noqa: E402
import tensorflow as tf  # noqa: E402

print("repository at", REPO)
print("python", sys.version.split()[0], "| tensorflow", tf.__version__, "| numpy", np.__version__,
      "| scipy", scipy.__version__, "| tqdm", tqdm.__version__)
try:
    import tensorflow.contrib.slim  # noqa: E402,F401
except ImportError as e:
    sys.exit(f"FAIL: import tensorflow.contrib.slim: {e}. The repository uses TensorFlow 1 APIs (tf.contrib, "
             f"tf.Session, tf.placeholder); tf.contrib does not exist in TensorFlow 2 (this is {tf.__version__})")

import dataset_input  # noqa: E402

START = time.time()


def done(message):
    global START
    print(f"{message} ({time.time() - START:.0f}s)")
    START = time.time()


# ---------------------------------------------------------------- the trigger shapes

img = np.zeros((32, 32, 3), dtype=np.uint8)
col = [101, 0, 25]
for method, pixels in (("pixel", [(11, 16)]), ("pattern", [(11, 16), (12, 17), (10, 17), (12, 15), (10, 15)]),
                       ("ell", [(11, 16), (12, 16), (11, 17)])):
    one = dataset_input.poison(img, method, [11, 16], col)
    batch = dataset_input.poison(np.stack([img, img]), method, [11, 16], col)
    marked = sorted(zip(*np.nonzero(one.any(axis=2))))
    assert marked == sorted(pixels), (method, marked)
    assert (one[11, 16] == col).all() and (batch[1] == one).all(), method
done("poison() ok: pixel, pattern and ell triggers, single image and batch")

# ---------------------------------------------------------------- random CIFAR-10 stand-ins

work = tempfile.mkdtemp(prefix="spectral-smoke-")
cifar = os.path.join(work, "cifar10")
os.makedirs(cifar)
rng = np.random.RandomState(0)
TARGET, CLEAN, EPS = 4, 9, 100
# few target-class images (compute_corr.py runs the network once per target-class example)
p = np.full(10, (1 - 0.004) / 9)
p[TARGET] = 0.004
for i in range(1, 6):
    labels = rng.choice(10, size=10000, p=p)
    with open(os.path.join(cifar, f"data_batch_{i}"), "wb") as f:
        pickle.dump({b"data": rng.randint(0, 256, (10000, 3072)).astype(np.uint8), b"labels": labels.tolist()}, f)
with open(os.path.join(cifar, "test_batch"), "wb") as f:
    pickle.dump({b"data": rng.randint(0, 256, (10000, 3072)).astype(np.uint8),
                 b"labels": rng.randint(0, 10, 10000).tolist()}, f)
with open(os.path.join(cifar, "batches.meta"), "wb") as f:
    pickle.dump({b"label_names": [b"airplane", b"automobile", b"bird", b"cat", b"deer",
                                  b"dog", b"frog", b"horse", b"ship", b"truck"]}, f)

with open(os.path.join(REPO, "config.json")) as f:
    config = json.load(f)
output = os.path.join(work, "output") + "/"
config["model"]["output_dir"] = output
config["training"].update(max_num_training_steps=30, num_output_steps=10, num_summary_steps=10,
                          num_checkpoint_steps=10, batch_size=64, step_size_schedule=[[0, 0.1], [20, 0.01]],
                          eval_during_training=False)
config["data"].update(cifar10_path=cifar, poison_eps=EPS, clean_label=CLEAN, target_label=TARGET)
with open(os.path.join(work, "smoke_config.json"), "w") as f:
    json.dump(config, f, indent=2)
config["training"]["max_num_training_steps"] = 10
with open(os.path.join(work, "smoke_retrain_config.json"), "w") as f:
    json.dump(config, f, indent=2)
done("random CIFAR-10 stand-ins and a 30-step config written")


def run(script, config_name):
    """Runs a repository script in its own process, from the scratch directory. Returns its output."""
    p = subprocess.Popen([sys.executable, os.path.join(REPO, script), "-c", os.path.join(work, config_name)],
                         cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True,
                         env=dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [REPO, os.environ.get("PYTHONPATH")]))))
    out = p.communicate()[0]
    if p.returncode != 0:
        print(out[-4000:])
        sys.exit(f"FAIL: {script} exited with code {p.returncode}")
    return out


def value(out, label):
    """The value after `label` on the last line that has it."""
    lines = [line for line in out.splitlines() if label in line]
    assert lines, f"no line with {label!r}"
    return lines[-1].split(label, 1)[1].strip()


# ---------------------------------------------------------------- train.py

out = run("train.py", "smoke_config.json")
assert int(value(out, "Num Poisoned Left:")) == EPS, value(out, "Num Poisoned Left:")
assert "Step 30:" in out, out[-1000:]
assert tf.train.latest_checkpoint(output).endswith("checkpoint-30"), tf.train.latest_checkpoint(output)
done(f"train.py ok: {EPS} poisoned training images (pixel trigger, label {CLEAN} -> {TARGET}), 30 steps, "
     f"training accuracy {value(out, 'training nat accuracy')}, checkpoint-30")

# ---------------------------------------------------------------- eval.py

out = run("eval.py", "smoke_config.json")
nat, pois = value(out, "natural:"), value(out, "poisoned:")
with open(os.path.join(work, "job_result.json")) as f:
    assert json.load(f) == {"nat": nat, "pois": pois}
done(f"eval.py ok: natural accuracy {nat}, poisoned (trigger -> target) accuracy {pois}")

# ---------------------------------------------------------------- compute_corr.py

out = run("compute_corr.py", "smoke_config.json")
scores = np.load(os.path.join(output, "scores.npy"))
removed = np.load(os.path.join(output, "removed_inds.npy"))
n_target = int(value(out, "Label, num ex:").split()[-1])
bad, good = int(value(out, "Num Bad Removed:")), int(value(out, "Num Good Rmoved:"))
assert len(scores) == n_target and np.isfinite(scores).all(), (len(scores), n_target)
assert len(removed) == bad + good and 0 < len(removed) < n_target, (len(removed), bad, good)
assert "Top 7 Singular Values:" in out
done(f"compute_corr.py ok: spectral scores for the {n_target} target-class examples; flagged {len(removed)} "
     f"({bad} of the {EPS} poisoned, {good} clean)")

# ---------------------------------------------------------------- train.py again, without the flagged examples

out = run("train.py", "smoke_retrain_config.json")
left = int(value(out, "Num Poisoned Left:"))
assert left == EPS - bad, (left, EPS, bad)
assert int(value(out, "Dataset Size:")) == 50000 - len(removed), value(out, "Dataset Size:")
done(f"retraining ok: the flagged examples are left out, {left} poisoned images left (as compute_corr.py said)")

print("SMOKE OK")
