"""
CPU smoke test for the DeepLIFT reference image. No GPU, no dataset, no network.

    docker run --rm -i tml-ref/deeplift python - < references/deeplift/smoke.py

DeepLIFT is a library, so the test exercises it the way its README does, on a small RANDOM
genomics-style model (one-hot DNA -> Conv1D -> Dense -> sigmoid):
  1. build and save a Keras model, convert it with kerasapi_conversion, and check that the
     DeepLIFT model's forward pass equals Keras's;
  2. compute importance scores in every NonlinearMxtsMode, and check DeepLIFT's
     summation-to-delta property: the scores add up to logit(input) - logit(reference);
  3. integrated gradients, and DeepLIFT with dinucleotide-shuffled references (dinuc_shuffle);
  4. the repository's own test suite (tests/, 53 tests), run with unittest in a scratch directory
     so the .h5 files the tests write do not land in the repository.

The repository is expected at /workspace (the reference image) or /workspace/deeplift (the
pipeline's layout for a repository that imports itself as a package). An installed `deeplift`
package (pip install .) is used first; otherwise the repository is put on the path, as its
.travis.yml does.
"""
import contextlib
import glob
import io
import os
import subprocess
import sys
import tempfile

REPO = "/workspace/deeplift" if os.path.isdir("/workspace/deeplift/tests") else "/workspace"
os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.append(REPO)

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

import keras  # noqa: E402
from keras import backend as K  # noqa: E402

import deeplift  # noqa: E402
from deeplift.conversion import kerasapi_conversion as kc  # noqa: E402
from deeplift.dinuc_shuffle import dinuc_shuffle  # noqa: E402
from deeplift.layers import NonlinearMxtsMode  # noqa: E402
from deeplift.util import compile_func, get_integrated_gradients_function, get_shuffle_seq_ref_function  # noqa: E402
from deeplift.visualization import viz_sequence  # noqa: E402,F401  (matplotlib)

print("python", sys.version.split()[0], "| tensorflow", tf.__version__, "| keras", keras.__version__,
      "| numpy", np.__version__, "| h5py", h5py.__version__, "| keras backend", K.backend(),
      "| gpu available", tf.test.is_gpu_available())
print("deeplift from", os.path.dirname(deeplift.__file__))
assert K.backend() == "tensorflow", "deeplift converts Keras models with the TensorFlow backend only"

work = tempfile.mkdtemp(prefix="deeplift-smoke-")


def convert(h5, mode):
    """kc.convert_model_from_saved_files, without its progress messages."""
    with contextlib.redirect_stdout(io.StringIO()):
        return kc.convert_model_from_saved_files(h5, nonlinear_mxts_mode=getattr(NonlinearMxtsMode, mode))


rng = np.random.RandomState(0)
np.random.seed(0)

# ---------------------------------------------------------------- 1. Keras model -> DeepLIFT model

L = 100   # sequence length; one-hot A/C/G/T
model = keras.models.Sequential([
    keras.layers.Conv1D(8, 5, activation="relu", input_shape=(L, 4)),
    keras.layers.MaxPooling1D(pool_size=4, strides=4),
    keras.layers.Conv1D(4, 3, activation="relu"),
    keras.layers.Flatten(),
    keras.layers.Dense(16, activation="relu"),
    keras.layers.Dense(2),
    keras.layers.Activation("sigmoid"),
])
model.compile(loss="binary_crossentropy", optimizer="sgd")
h5 = os.path.join(work, "model.h5")
model.save(h5)

X = np.eye(4)[rng.randint(0, 4, size=(8, L))].astype("float32")   # 8 random one-hot sequences
keras_logits = compile_func([model.layers[0].input, K.learning_phase()], model.layers[-2].output)
keras_out = model.predict(X)

dl = convert(h5, "Rescale")
fprop = compile_func([dl.get_layers()[0].get_activation_vars()], dl.get_layers()[-1].get_activation_vars())
np.testing.assert_allclose(fprop(X), keras_out, rtol=1e-5, atol=1e-6)
print("conversion ok: %d DeepLIFT layers, forward pass equals Keras" % len(dl.get_layers()))

# ---------------------------------------------------------------- 2. scores in every mode

ref = np.zeros_like(X)
delta = keras_logits([X, 0]) - keras_logits([ref, 0])   # target: the logits (layer -2), as the README says
for mode in ("DeepLIFT_GenomicsDefault", "RevealCancel", "Rescale", "Gradient", "GuidedBackprop"):
    dl = convert(h5, mode)
    contribs = dl.get_target_contribs_func(find_scores_layer_idx=0, target_layer_idx=-2)
    for task in (0, 1):
        scores = np.array(contribs(task_idx=task, input_data_list=[X], input_references_list=[ref],
                                   batch_size=4, progress_update=None))
        assert scores.shape == X.shape and np.isfinite(scores).all(), (mode, scores.shape)
        if mode not in ("Gradient", "GuidedBackprop"):   # DeepLIFT modes: summation-to-delta
            np.testing.assert_allclose(scores.sum(axis=(1, 2)), delta[:, task], rtol=1e-3, atol=1e-4,
                                       err_msg=f"{mode} task {task}: scores do not sum to the logit change")
    print(f"scores ok: {mode}" + ("" if mode in ("Gradient", "GuidedBackprop") else ", sum to delta"))

# ---------------------------------------------------------------- 3. integrated gradients, shuffled references

dl = convert(h5, "Gradient")
grads = dl.get_target_multipliers_func(find_scores_layer_idx=0, target_layer_idx=-2)
ig = get_integrated_gradients_function(grads, num_intervals=50)
ig_scores = np.array(ig(task_idx=0, input_data_list=[X], input_references_list=[ref], batch_size=50))
# completeness holds only approximately (50 steps through ReLUs)
err = np.abs(ig_scores.sum(axis=(1, 2)) - delta[:, 0]).max()
assert ig_scores.shape == X.shape and err < 0.05 * np.abs(delta[:, 0]).max() + 1e-3, err
print("integrated gradients ok, completeness error %.2g" % err)

shuffled = dinuc_shuffle(X[0], num_shufs=3, rng=np.random.RandomState(1))
assert shuffled.shape == (3, L, 4)


def dinucleotides(onehot):
    t = onehot.argmax(axis=-1)
    return sorted(zip(t[:-1], t[1:]))


assert all(dinucleotides(s) == dinucleotides(X[0]) for s in shuffled), "dinucleotide counts changed"
dl = convert(h5, "DeepLIFT_GenomicsDefault")
with_shuffled_refs = get_shuffle_seq_ref_function(
    dl.get_target_contribs_func(find_scores_layer_idx=0, target_layer_idx=-2), shuffle_func=dinuc_shuffle)
scores = np.array(with_shuffled_refs(task_idx=0, input_data_sequences=X, num_refs_per_seq=5, batch_size=20))
assert scores.shape == X.shape and np.isfinite(scores).all(), scores.shape
print("dinucleotide-shuffled references ok")

# ---------------------------------------------------------------- 4. the repository's own tests

# unittest, not pytest: the image needs only the library's own dependencies. One test file imports
# nose (nose.tools.raises); without nose that file is reported as skipped, not as a failure.
RUNNER = r"""
import importlib.util, sys, unittest
suite, skipped = unittest.TestSuite(), []
for i, path in enumerate(sys.argv[1:]):
    spec = importlib.util.spec_from_file_location("deeplift_test_%d" % i, path)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except ImportError as e:
        if getattr(e, "name", "") in ("nose", "pytest"):
            skipped.append("%s (needs %s)" % (path.split("/tests/")[-1], e.name))
            continue
        raise
    suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(module))
result = unittest.TextTestRunner(stream=sys.stdout, verbosity=1).run(suite)
print("RAN %d FAILED %d ERRORS %d SKIPPED_FILES %s" % (result.testsRun, len(result.failures),
      len(result.errors), "; ".join(skipped) or "none"))
sys.exit(0 if result.wasSuccessful() else 1)
"""
tests = sorted(glob.glob(os.path.join(REPO, "tests", "**", "test_*.py"), recursive=True))
assert tests, f"no tests found under {REPO}/tests"
env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1",
           PYTHONPATH=os.pathsep.join(filter(None, [os.environ.get("PYTHONPATH"), REPO])))
scratch = os.path.join(work, "tests")
os.makedirs(scratch)
p = subprocess.run([sys.executable, "-c", RUNNER, *tests], cwd=scratch, env=env,
                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
summary = [line for line in p.stdout.splitlines() if line.startswith("RAN ")]
if p.returncode != 0 or not summary:
    print(p.stdout[-4000:])
    sys.exit(f"the repository's tests failed (exit code {p.returncode})")
_, ran, _, failed, _, errors, _, skipped = summary[-1].split(" ", 7)
print(f"repository tests ok: {ran} tests in {len(tests)} files passed; skipped files: {skipped}")

print("SMOKE OK")
