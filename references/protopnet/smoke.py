"""
CPU smoke test for the ProtoPNet ("This Looks Like That", NeurIPS 2019) reference image.
No GPU, no dataset, no network.

    docker run --rm -i tml-ref/protopnet python - < references/protopnet/smoke.py

ProtoPNet trains on CUB-200 (a manual download, then cropping and augmentation) with ImageNet-
pretrained backbones, and calls .cuda() everywhere. This test makes .cuda() a no-op, gives the
pretrained-weight download random weights instead, builds a tiny 2-class dataset of RANDOM images
in CUB's folder layout, writes its own small settings.py, and then runs the repository's scripts, in
a scratch directory, in the order its README gives:

    img_aug.py          Augmentor: rotate / skew / shear the training images
    main.py             warm-up epoch, joint epoch, prototype push (saves prototype images and
                        bounding boxes), 20 last-layer iterations
    run_pruning.py      prototype pruning (k nearest patches) and 100 last-layer iterations
    global_analysis.py  nearest training / test patches of every prototype
    local_analysis.py   the prototypes that one test image activates most

It also builds every backbone the repository supports (ResNet, DenseNet, VGG) as a ProtoPNet and
runs it forward. The settings: ResNet-18, 224x224, 10 prototypes per class (CUB uses 2000 for 200
classes); main.py trains on train_cropped/ (3 images per class) instead of the augmented set.

KNOWN REPO BUG: img_aug.py passes a relative output_directory to Augmentor, which resolves it
against each class's source folder. The first pipeline writes its images to
train_cropped/<class>/datasets/cub200_cropped/train_cropped_augmented/<class>/, the next one then
finds no images in that class folder ("IndexError: There are no images in the pipeline"), and
train_cropped_augmented/ stays empty. The reference image makes the path absolute (sed). If an image
does not, the test reports the bug and goes on.
KNOWN REPO LIMITATION: local_analysis.py hard-codes the top k = 50 classes (CUB has 200), so with
2 classes it stops at torch.topk, after the most-activated-prototype part, which the test checks.

The scripts save whole models (torch.save(model)) and load them with torch.load(path). torch 2.6
and later load weights only by default, so those loads fail there; the test says so.

With the real data (needs an NVIDIA GPU the image's torch supports; CUB-200 prepared as in the
README under ./datasets/cub200_cropped):
    docker run --rm --gpus all -v "$PWD/datasets:/app/datasets" -v "$PWD/saved_models:/app/saved_models" \
        tml-ref/protopnet python main.py
"""
import contextlib
import glob
import io
import os
import runpy
import shutil
import sys
import tempfile
import time

MARKERS = ("model.py", "push.py", "train_and_test.py", "img_aug.py")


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


REPO = find_repo(MARKERS, ("ProtoPNet", "protopnet"))
if REPO is None:
    sys.exit("FAIL: repository not found: no directory with " + ", ".join(MARKERS))
os.environ.setdefault("MPLBACKEND", "Agg")

import cv2  # noqa: E402
import matplotlib  # noqa: E402
import numpy as np  # noqa: E402
import PIL  # noqa: E402
import torch  # noqa: E402
import torch.utils.model_zoo  # noqa: E402
import torchvision  # noqa: E402
from PIL import Image  # noqa: E402

import Augmentor  # noqa: E402

print("repository at", REPO)
print("python", sys.version.split()[0], "| torch", torch.__version__, "| torchvision", torchvision.__version__,
      "| numpy", np.__version__, "| opencv", cv2.__version__, "| Augmentor", getattr(Augmentor, "__version__", "?"),
      "| Pillow", PIL.__version__, "| matplotlib", matplotlib.__version__, "| cuda available", torch.cuda.is_available())

# ---------------------------------------------------------------- CPU, weights and data stand-ins

# KNOWN REPO LIMITATION: .cuda() is hard-coded in every script. Make it a no-op so the code runs on CPU.
torch.Tensor.cuda = lambda self, *a, **k: self
torch.nn.Module.cuda = lambda self, *a, **k: self


def random_imagenet_weights(url, model_dir=None, *args, **kwargs):
    """Stands in for the ImageNet download: torchvision's randomly initialized model of the same name."""
    arch = os.path.basename(url).split("-")[0]   # e.g. resnet18-5c106cde.pth -> resnet18
    return getattr(torchvision.models, arch)().state_dict()


torch.utils.model_zoo.load_url = random_imagenet_weights

work = tempfile.mkdtemp(prefix="protopnet-smoke-")
data = os.path.join(work, "datasets", "cub200_cropped")
CLASSES = ["001.Black_footed_Albatross", "002.Laysan_Albatross"]
N_TRAIN, N_TEST = 3, 2
rng = np.random.RandomState(0)
for split, n in (("train_cropped", N_TRAIN), ("test_cropped", N_TEST)):
    for c, cls in enumerate(CLASSES):
        os.makedirs(os.path.join(data, split, cls))
        for k in range(n):
            # random noise, tinted per class, so that the classes differ a little
            img = rng.randint(0, 160, (96, 96, 3)).astype(np.uint8)
            img[..., 2 * c] += 90
            Image.fromarray(img).save(os.path.join(data, split, cls, "img_%d.jpg" % k))

SETTINGS = """
base_architecture = 'resnet18'
img_size = 224
prototype_shape = (20, 128, 1, 1)
num_classes = 2
prototype_activation_function = 'log'
add_on_layers_type = 'regular'
experiment_run = 'smoke'

data_path = './datasets/cub200_cropped/'
train_dir = data_path + 'train_cropped/'
test_dir = data_path + 'test_cropped/'
train_push_dir = data_path + 'train_cropped/'
train_batch_size = 8
test_batch_size = 8
train_push_batch_size = 8

joint_optimizer_lrs = {'features': 1e-4, 'add_on_layers': 3e-3, 'prototype_vectors': 3e-3}
joint_lr_step_size = 5
warm_optimizer_lrs = {'add_on_layers': 3e-3, 'prototype_vectors': 3e-3}
last_layer_optimizer_lr = 1e-4
coefs = {'crs_ent': 1, 'clst': 0.8, 'sep': -0.08, 'l1': 1e-4}

num_train_epochs = 2
num_warm_epochs = 1
push_start = 1
push_epochs = [1]
"""
with open(os.path.join(work, "settings.py"), "w") as f:
    f.write(SETTINGS)
# main.py copies these from the current directory into the model directory
for name in ("main.py", "resnet_features.py", "model.py", "train_and_test.py"):
    os.symlink(os.path.join(REPO, name), os.path.join(work, name))
os.chdir(work)
sys.path[:0] = [work, REPO]   # the smoke settings.py first, then the repository
torch.manual_seed(0)

START = time.time()


def done(message):
    global START
    print(f"{message} ({time.time() - START:.0f}s)")
    START = time.time()


def run_script(name, *argv, show_failure=True):
    """Runs a repository script as __main__; returns its globals. Prints the output tail if it fails."""
    sys.argv = [name, *argv]
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            return runpy.run_path(os.path.join(REPO, name), run_name="__main__")
    except BaseException as e:
        e.output_tail = out.getvalue()[-3000:]
        if show_failure or "weights_only" in str(e):
            print(e.output_tail)
        if "weights_only" in str(e):
            sys.exit(f"FAIL: {name}: torch.load of a whole model failed: torch {torch.__version__} loads weights "
                     "only by default (since 2.6), and ProtoPNet saves whole models with torch.save(model). "
                     "The environment needs torch < 2.6, or TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1")
        raise


import model  # noqa: E402

# ---------------------------------------------------------------- every backbone as a ProtoPNet

x = torch.randn(1, 3, 224, 224)
archs = sorted(model.base_architecture_to_features)
for arch in archs:
    net = model.construct_PPNet(base_architecture=arch, pretrained=False, img_size=224,
                                prototype_shape=(20, 128, 1, 1), num_classes=2)
    with torch.no_grad():
        logits, min_distances = net.eval()(x)
    assert logits.shape == (1, 2) and min_distances.shape == (1, 20), (arch, logits.shape, min_distances.shape)
    del net
done(f"backbones ok: {len(archs)} ProtoPNets build and run forward ({', '.join(archs)})")

# ---------------------------------------------------------------- img_aug.py

try:
    run_script("img_aug.py", show_failure=False)
    error = None
except (IndexError, OSError) as e:   # IndexError: Augmentor found no images; OSError: paths
    error = e
augmented = os.path.join(data, "train_cropped_augmented")
counts = {c: len(os.listdir(os.path.join(augmented, c))) if os.path.isdir(os.path.join(augmented, c)) else 0
          for c in CLASSES}
nested = glob.glob(os.path.join(data, "train_cropped", "*", "datasets"))
if error is None and all(counts.values()):
    done(f"img_aug.py ok: {sum(counts.values())} augmented images in train_cropped_augmented/ "
         f"({', '.join(str(n) for n in counts.values())} per class)")
elif nested:
    n = len(glob.glob(os.path.join(data, "train_cropped", "*", "datasets", "**", "*.*"), recursive=True))
    print(f"img_aug.py: KNOWN REPO BUG: Augmentor wrote {n} images under train_cropped/<class>/datasets/... "
          "(relative output_directory), not train_cropped_augmented/"
          + (f", then stopped: {type(error).__name__}: {error}" if error else ""))
    for d in nested:   # keep the push set clean for the next steps
        shutil.rmtree(d)
    done("img_aug.py ran")
else:
    if error is not None:
        print(getattr(error, "output_tail", ""))
    sys.exit(f"FAIL: img_aug.py wrote no augmented images ({counts}; {type(error).__name__ if error else 'no error'}: "
             f"{error or ''})")

# ---------------------------------------------------------------- main.py: train, push, last layer

g = run_script("main.py")
model_dir = "./saved_models/resnet18/smoke/"
epoch_dir = os.path.join(model_dir, "img", "epoch-1")
bb = np.load(os.path.join(epoch_dir, "bb1.npy"))
assert bb.shape == (20, 6), bb.shape   # per prototype: image index, 4 box coordinates, class
for j in range(20):
    for prefix in ("prototype-img", "prototype-img-original", "prototype-self-act"):
        assert os.path.exists(os.path.join(epoch_dir, f"{prefix}{j}.{'npy' if prefix == 'prototype-self-act' else 'png'}")), (prefix, j)
assert "push" in open(os.path.join(model_dir, "train.log")).read()
done(f"main.py ok: warm-up and joint epochs, push of 20 prototypes (images, boxes), 20 last-layer iterations, "
     f"test accuracy {g['accu']:.2f}")

import save  # noqa: E402

# main.py saves a model only above 70% accuracy; save the pushed one the same way, at any accuracy
save.save_model_w_condition(model=g["ppnet"], model_dir=model_dir, model_name="1push", accu=g["accu"],
                            target_accu=-1, log=lambda *a: None)
model_name = f"1push{g['accu']:.4f}.pth"
assert os.path.exists(os.path.join(model_dir, model_name))

# ---------------------------------------------------------------- run_pruning.py

run_script("run_pruning.py", "-modeldir", model_dir, "-model", model_name)
pruned_dir = os.path.join(model_dir, "pruned_prototypes_epoch1_k6_pt3")
log = open(os.path.join(pruned_dir, "prune.log")).read()
assert "prune" in log and "iteration: \t99" in log, log[-500:]
done(f"run_pruning.py ok: pruned with k=6 nearest patches, 100 last-layer iterations ({pruned_dir})")

# ---------------------------------------------------------------- global_analysis.py

run_script("global_analysis.py", "-modeldir", model_dir, "-model", model_name)
nearest = os.path.join(model_dir, model_name.split(".pth")[0] + "_nearest_train")
saved = glob.glob(os.path.join(nearest, "*", "*.png"))
assert len(os.listdir(nearest)) >= 20 and len(saved) >= 20 * 6, (len(os.listdir(nearest)), len(saved))
done(f"global_analysis.py ok: nearest training and test patches of the 20 prototypes ({len(saved)} images)")

# ---------------------------------------------------------------- local_analysis.py

img_dir = os.path.join(work, "local_analysis", "Albatross_Class0")
os.makedirs(img_dir)
shutil.copy(os.path.join(data, "test_cropped", CLASSES[0], "img_0.jpg"), img_dir)
try:
    run_script("local_analysis.py", "-modeldir", model_dir, "-model", model_name,
               "-imgdir", img_dir, "-img", "img_0.jpg", "-imgclass", "0", show_failure=False)
    print("local_analysis.py: ran to the end (the top-50-classes limit did not apply)")
except (ImportError, OSError) as e:
    sys.exit(f"FAIL: local_analysis.py: {type(e).__name__}: {e} (an environment problem)")
except RuntimeError as e:
    if "out of range" not in str(e):
        print(getattr(e, "output_tail", ""))
        raise
    print(f"local_analysis.py: KNOWN REPO LIMITATION: top k = 50 classes with 2 classes: {e}")
analysis = glob.glob(os.path.join(img_dir, "resnet18", "smoke", model_name, "most_activated_prototypes", "*.png"))
assert len(analysis) >= 10 * 4, len(analysis)   # per top-10 prototype: prototype, patch, box, activation map
done(f"local_analysis.py ok: the 10 most activated prototypes of a test image ({len(analysis)} images)")

print("SMOKE OK")
