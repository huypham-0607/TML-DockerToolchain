"""
CPU smoke test for the Certified Watermarks reference image. No GPU, no dataset, no network.

    docker run --rm -i tml-ref/cert_watermark python - < references/cert_watermark/smoke.py

The repository calls .cuda() in every train / test / attack loop, and every script downloads
MNIST or CIFAR when it starts. This test makes .cuda() a no-op (the code is otherwise
device-agnostic), replaces the torchvision datasets with tiny RANDOM stand-ins, and then runs the
repository's own scripts end to end, in a temporary directory, with small settings:

    mnist.py          certified watermark training (robust noise step included), writes a checkpoint
    mnist_attack.py   hard-label distillation attack on that checkpoint
    cifar10.py        watermark training on CIFAR-10
    cifar10_certify.py  the certificate (scipy) on that checkpoint

It also builds all nine watermark sets, runs every model forward, and calls the other three attacks
(soft distillation, L2 distillation, fine-tuning) directly. mnist_certify.py, cifar100_certify.py and
`mnist_attack.py --attack finetune` are broken in the repository: the test runs them and reports
the error as a KNOWN REPO BUG, but fails if the error is a missing module (an environment problem).

With the real data (downloads MNIST; needs an NVIDIA GPU, the code calls .cuda()):
    docker run --rm --gpus all tml-ref/cert_watermark python mnist.py --watermarkType textoverlay
"""
import argparse
import contextlib
import io
import os
import runpy
import sys
import tempfile
import time

import numpy as np
import PIL
import scipy
import torch
import torchvision
from PIL import Image

REPO = "/workspace"
sys.path.insert(0, REPO)

print("python", sys.version.split()[0], "| torch", torch.__version__, "| torchvision", torchvision.__version__,
      "| numpy", np.__version__, "| scipy", scipy.__version__, "| Pillow", PIL.__version__,
      "| cuda available", torch.cuda.is_available())

# ---------------------------------------------------------------- CPU and data stand-ins

# KNOWN REPO LIMITATION: .cuda() is hard-coded everywhere. Make it a no-op so the code runs on CPU,
# also on a GPU host (the test builds some models and loaders itself, on CPU).
torch.Tensor.cuda = lambda self, *a, **k: self
torch.nn.Module.cuda = lambda self, *a, **k: self


def tiny_dataset(mode, size, n_classes):
    """A torchvision-style dataset class of random PIL images ('L' 28x28 like MNIST, 'RGB' 32x32 like CIFAR)."""

    class Tiny(torch.utils.data.Dataset):
        def __init__(self, root=None, train=True, download=False, transform=None, **_):
            n = 160 if train else 64
            rng = np.random.RandomState(1 if train else 2)
            shape = (size, size) if mode == "L" else (size, size, 3)
            self.images = [Image.fromarray(rng.randint(0, 256, shape, dtype=np.uint8), mode) for _ in range(n)]
            self.targets = [i % n_classes for i in range(n)]
            self.transform = transform

        def __len__(self):
            return len(self.targets)

        def __getitem__(self, i):
            img = self.images[i].copy()   # the textoverlay watermark draws on the returned image
            return (self.transform(img) if self.transform else img), self.targets[i]

    return Tiny


torchvision.datasets.MNIST = tiny_dataset("L", 28, 10)
torchvision.datasets.CIFAR10 = tiny_dataset("RGB", 32, 10)
torchvision.datasets.CIFAR100 = tiny_dataset("RGB", 32, 100)

# the scripts read ./verdana.ttf and write ./models/*.pth: run them in a scratch directory
work = tempfile.mkdtemp(prefix="cert-wm-smoke-")
os.makedirs(os.path.join(work, "models"))
os.symlink(os.path.join(REPO, "verdana.ttf"), os.path.join(work, "verdana.ttf"))
os.chdir(work)
torch.manual_seed(0)

# each Nets/*_models.py runs a test() at import that calls .cuda() and prints the output size
with contextlib.redirect_stdout(io.StringIO()):
    from Attacks import test_distil_hard_l2, test_distil_soft, test_fine_tune  # noqa: E402
    from Nets import cifar10_models, cifar100_models, mnist_models  # noqa: E402
    import watermarks  # noqa: E402
START = time.time()


def done(message):
    global START
    print(f"{message} ({time.time() - START:.0f}s)")
    START = time.time()


def run_script(name, *argv, show_failure=True):
    """Runs a repository script as __main__; returns its stdout. Prints the tail if it fails."""
    sys.argv = [name, *argv]
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            runpy.run_path(os.path.join(REPO, name), run_name="__main__")
    except BaseException:
        if show_failure:
            print(out.getvalue()[-2000:])
        raise
    return out.getvalue()


def known_bug(name, *argv, label=""):
    """Runs a script that is broken in the repository; the error must not be an environment problem."""
    try:
        run_script(name, *argv, show_failure=False)
    except (ImportError, OSError) as e:
        sys.exit(f"FAIL: {name}: {type(e).__name__}: {e} (environment problem, not the known repo bug)")
    except Exception as e:  # noqa: BLE001 - the repository bug itself
        print(f"{label or name}: KNOWN REPO BUG: {type(e).__name__}: {e}")
        return
    print(f"{name}: ran without the known bug (the repository may have been fixed)")


# ---------------------------------------------------------------- watermark sets and models

for kind in ("textoverlay", "noise", "unrelated"):
    for data, channels in (("mnist", 1), ("cifar10", 3), ("cifar100", 3)):
        with contextlib.redirect_stdout(io.StringIO()):
            wm = getattr(watermarks, f"watermark_{kind}_{data}")(count=8)
        assert len(wm) == 8, (kind, data, len(wm))
        img, label = wm[0]
        assert tuple(img.shape) == (channels, 32, 32) and label == 4, (kind, data, img.shape, label)
done("watermark sets ok: textoverlay, noise, unrelated x mnist, cifar10, cifar100")

x1, x3 = torch.randn(2, 1, 32, 32), torch.randn(2, 3, 32, 32)
for label, net, x, classes in [
    ("mnist ResNet18", mnist_models.ResNet18(), x1, 10), ("mnist ResNet34", mnist_models.ResNet34(), x1, 10),
    ("cifar10 ResNet18", cifar10_models.ResNet18(), x3, 10), ("cifar10 ResNet50", cifar10_models.ResNet50(), x3, 10),
    ("cifar100 resnet18", cifar100_models.resnet18(), x3, 100), ("cifar100 resnet50", cifar100_models.resnet50(), x3, 100),
]:
    with torch.no_grad():
        out = net.eval()(x)
    assert out.shape == (2, classes), (label, out.shape)
done("models forward ok: mnist, cifar10, cifar100 ResNets")

# ---------------------------------------------------------------- the scripts, end to end

SMALL = ["--watermarkCount", "4", "--wm_batch_size", "4", "--train_batch_size", "32", "--test_batch_size", "32"]
# --warmup_epochs -1: the robust (noisy-weights) training step runs from the first epoch
TRAIN = SMALL + ["--epochs", "1", "--warmup_epochs", "-1", "--robust_noise", "0.1",
                 "--robust_noise_step", "0.05", "--avgtimes", "1"]

run_script("mnist.py", "--watermarkType", "textoverlay", *TRAIN)
mnist_ckpt = os.path.join(work, "models", "watermark_textoverlay_mnist_certify.pth")
state = torch.load(mnist_ckpt, map_location="cpu")
assert {"epoch", "model_state_dict", "optimizer_state_dict"} <= set(state), list(state)
done("mnist.py ok: certified watermark training, checkpoint " + os.path.basename(mnist_ckpt))

out = run_script("mnist_attack.py", "--watermarkType", "textoverlay", "--attack", "distil_hard",
                 "--load_path", mnist_ckpt, "--epochs", "1", *SMALL)
assert "Test ACC" in out and "Print BB WM ACC" in out, out[-500:]
done("mnist_attack.py ok: distil_hard attack")

run_script("cifar10.py", "--watermarkType", "textoverlay", *TRAIN)
cifar10_ckpt = os.path.join(work, "models", "watermark_textoverlay_cifar10_certify.pth")
assert os.path.isfile(cifar10_ckpt)
done("cifar10.py ok: certified watermark training")

# --times 100: at least 44 is needed, or certify() fails for epsilon 2.0 (see references/README.md)
out = run_script("cifar10_certify.py", "--watermarkType", "textoverlay", "--load_path", cifar10_ckpt,
                 "--times", "100", *SMALL)
assert "WM Median is" in out and out.count("Epsilon :") == 10, out[-500:]
done("cifar10_certify.py ok: certificate for 10 epsilons")

# the other three attacks, called directly with the repository's own model and a checkpoint
net = torch.nn.DataParallel(mnist_models.ResNet18())
net.load_state_dict(state["model_state_dict"])
with contextlib.redirect_stdout(io.StringIO()):
    wm = watermarks.watermark_textoverlay_mnist(count=8)
mnist = torchvision.datasets.MNIST(train=True, transform=torchvision.transforms.Compose([
    torchvision.transforms.RandomCrop(32, padding=4), torchvision.transforms.ToTensor()]))
loaders = {"train": torch.utils.data.DataLoader(torch.utils.data.Subset(mnist, range(32)), batch_size=16),
           "test": torch.utils.data.DataLoader(torch.utils.data.Subset(mnist, range(32, 64)), batch_size=16),
           "wm": torch.utils.data.DataLoader(wm, batch_size=8)}
args = argparse.Namespace(epochs=1, lr=1e-3, wd=1e-4, robust_noise=1.0)
for attack in (test_distil_soft, test_distil_hard_l2, test_fine_tune):
    with contextlib.redirect_stdout(io.StringIO()):
        attack(args, net, loaders)
done("attacks ok: distil_soft, distil_hard_l2, fine_tune")

# ---------------------------------------------------------------- known repository bugs

# mnist_certify.py: no --times option, and no certify() / numpy / scipy (cifar10_certify.py has them)
known_bug("mnist_certify.py", "--load_path", mnist_ckpt, *SMALL)
# cifar100_certify.py: counts predictions in `classes = [0] * 11` (100 classes), and has no certify(),
# numpy or scipy imports
c100 = os.path.join(work, "models", "cifar100_untrained.pth")
torch.save({"model_state_dict": torch.nn.DataParallel(cifar100_models.resnet18()).state_dict()}, c100)
known_bug("cifar100_certify.py", "--load_path", c100, "--times", "1", *SMALL)
# --attack finetune picks the fine-tune data split, but the function is test_fine_tune
known_bug("mnist_attack.py", "--attack", "finetune", "--load_path", mnist_ckpt, "--epochs", "1", *SMALL,
          label="mnist_attack.py --attack finetune")

print("SMOKE OK")
