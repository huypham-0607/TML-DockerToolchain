# Reference Dockerfiles

Hand-made Dockerfiles for the nine trustworthy-ML repositories the toolchain targets.
Each one is a known-good answer to compare the pipeline's generated Dockerfile against.

| Folder | Repository | Commit | Python | torch | Runs on CPU? |
| --- | --- | --- | --- | --- | --- |
| `ipmix/` | [hzlsaber/IPMix](https://github.com/hzlsaber/IPMix) | `050bcb6` | 3.10 | 2.0.1 | Augmentation and models yes. Training no: `cifar.py` calls `.cuda()`. |
| `ffb/` | [ahxt/fair_fairness_benchmark](https://github.com/ahxt/fair_fairness_benchmark) | `394f020` | 3.8 | 1.13.1 | Mostly. ERM and the Diff* methods run on CPU. HSIC and PR do not: `src/loss.py` calls `.cuda()` directly. |
| `ep_bnp/` | [RJ-T/NIPS2022_EP_BNP](https://github.com/RJ-T/NIPS2022_EP_BNP) | `af5150d` | 3.8 | 1.12.1 | Training yes (`--device cpu`). Defenses no: `defense.py` calls `.cuda()`. |
| `uap/` | [faiimea/UAP](https://github.com/faiimea/UAP) | `9f66dd0` | 3.8 | 2.2.0 | Models and ART attacks yes. `main.py` no: it needs files from the authors' machine. |
| `cert_watermark/` | [arpitbansal297/Certified_Watermarks](https://github.com/arpitbansal297/Certified_Watermarks) | `411e00e` | 3.8 | 1.11.0 | No: every script calls `.cuda()`, already when it imports the models. With `.cuda()` patched out (the smoke test does), training, attacks and the certificate run. |
| `deeplift/` | [kundajelab/deeplift](https://github.com/kundajelab/deeplift) | `0201a21` | 3.7 | none (TensorFlow 1.14, Keras 2.2.4) | Yes. A library: conversion, scores and its own tests all run on CPU. |
| `optimized_preprocessing/` | [fair-preprocessing/nips2017](https://github.com/fair-preprocessing/nips2017) | `8b29775` | 2.7 | none (cvxpy 0.4.11, scikit-learn 0.19) | Yes. Jupyter notebooks with no GPU code; the data ships with the repository. |
| `protopnet/` | [cfchen-duke/ProtoPNet](https://github.com/cfchen-duke/ProtoPNet) | `81bf2b7` | 3.10 | 2.3.1 (CUDA 12.1 build, from the base image) | No: every script calls `.cuda()`. With `.cuda()` patched out (the smoke test does), training, push, pruning and both analyses run. |
| `spectral_signatures/` | [MadryLab/backdoor_data_poisoning](https://github.com/MadryLab/backdoor_data_poisoning) | `c15096f` | 3.8 | none (TensorFlow 1.15.5, NVIDIA's build) | Yes. TensorFlow places the ops itself. Training for the config's 80,000 steps is slow on CPU. |

Each folder has:

- `Dockerfile`: the reference. The header comment says why each version was chosen and what in the repository had to be worked around.
- `smoke.py`: a CPU smoke test that needs no GPU, no dataset and no network. It is piped into the container, so the repository itself is not changed. It prints `SMOKE OK` at the end.

## Run

You need Docker and a few GB of free disk per image. With the CUDA builds of PyTorch the images were 3 to 9 GB each. The default CPU builds are much smaller.

```bash
references/run.sh ffb        # one of the names in repos.txt
references/run.sh all        # all of them
CLEAN=1 references/run.sh all   # remove each image after its smoke test
```

`run.sh` builds `tml-ref/<name>:latest`, then runs `smoke.py` in a container without a network.

**How the repository gets into the image:**

- **`ffb`, `ep_bnp`, `uap`, `cert_watermark`, `deeplift`:** the Dockerfile clones the repository itself (`git clone`, then `git checkout` of the pinned commit). The Dockerfile works on its own, without a local clone:

  ```bash
  docker build -t tml-ref/ffb references/ffb
  docker run --rm -i --network none tml-ref/ffb python - < references/ffb/smoke.py
  ```

- **`ipmix`, `optimized_preprocessing`, `protopnet`, `spectral_signatures`:** the Dockerfile copies a local clone (`COPY . /workspace`; `COPY . .` into `/app` for the other three). `run.sh` first clones the repository at the pinned commit into `references/.repos/<name>` (Git ignores this folder) and uses that clone as the build context.

### Torch build: CPU or GPU

The images install the **CPU** build of PyTorch. It works on any machine and skips the several GB of NVIDIA libraries in the CUDA builds.
For an NVIDIA GPU host, pass the CUDA index:

```bash
BUILD_ARGS="--build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu118" references/run.sh ipmix
```

Use `cu116` for `ffb` and `ep_bnp`: torch 1.12 and 1.13 have no `cu118` builds. Use `cu113` for `cert_watermark` (torch 1.11).
`deeplift` has no torch and no build argument: TensorFlow 1.14 on CPU.
`optimized_preprocessing` has no torch and no build argument: Python 2.7, CPU only.
`protopnet` has no build argument either: its base image, `pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime`, already has the CUDA build (12.7 GB image). torch 2.3.1 supports GPUs up to sm_90, so not the RTX 50 series.
`spectral_signatures` has no torch and no build argument: NVIDIA's TensorFlow 1 container (`nvcr.io/nvidia/tensorflow:23.03-tf1-py3`, 24.8 GB image) has the CUDA build and also runs on CPU.

### Run the real code

These commands use the real datasets. They take longer and download data.

```bash
# FFB: download datasets.zip (Dropbox link in the repo's datasets/readme.md), unzip to ./datasets
docker run --rm -v "$PWD/datasets:/workspace/datasets" tml-ref/ffb \
    python -u ffb_tabular_erm.py --dataset adult --model erm --sensitive_attr sex --target_attr income

# EP/BNP: downloads CIFAR-10 (~170 MB). One epoch on CPU is slow.
docker run --rm tml-ref/ep_bnp python train.py --device cpu --epochs 1 \
    --attack-type badnets --poisoning-rate 0.1 --trigger-size 3 --manual-seed 0

# IPMix: needs an NVIDIA GPU (build with the CUDA index), the mixing set from the README, and CIFAR.
docker run --rm --gpus all -v "$PWD/data:/data" tml-ref/ipmix \
    python cifar.py --dataset cifar10 --data-path /data --mixing-set /data/mixing_set --model wrn --no-jsd

# Certified Watermarks: needs an NVIDIA GPU (build with the cu113 index). Downloads MNIST into ./data.
# Then attack and certify the checkpoint it writes to ./models (use cifar10_certify.py: mnist_certify.py is broken).
docker run --rm --gpus all -v "$PWD/data:/workspace/data" -v "$PWD/models:/workspace/models" tml-ref/cert_watermark \
    python mnist.py --watermarkType textoverlay --epochs 100

# DeepLIFT: the repository's own test suite, as its .travis.yml runs it (53 tests, about 2 minutes on CPU)
docker run --rm tml-ref/deeplift python -m pytest -q tests

# ProtoPNet: needs an NVIDIA GPU (sm_90 or older) and CUB-200-2011, cropped with bounding_boxes.txt and
# split with train_test_split.txt into ./datasets/cub200_cropped/{train_cropped,test_cropped} (the
# repository has no script for that; see its README.txt). Then augment, and train with settings.py.
docker run --rm --gpus all --shm-size 8g -v "$PWD/datasets:/app/datasets" -v "$PWD/saved_models:/app/saved_models" \
    tml-ref/protopnet bash -c "python img_aug.py && python main.py"

# Spectral Signatures: CIFAR-10, python version (https://www.cs.toronto.edu/~kriz/cifar.html): put the files of
# its cifar-10-batches-py folder in ./cifar10 (config.json reads /scratch/datasets/cifar10). train.py trains
# (80,000 steps), compute_corr.py flags examples into output/removed_inds.npy; train.py again retrains without them.
docker run --rm --gpus all -v "$PWD/cifar10:/scratch/datasets/cifar10" -v "$PWD/output:/app/output" \
    tml-ref/spectral_signatures bash -c "python train.py && python compute_corr.py"

# Optimized Pre-Processing: the notebooks, as the README says (the data is in the repository).
# Open http://127.0.0.1:8888 with the token it prints, then Adult/code or compas/code.
docker run --rm -p 127.0.0.1:8888:8888 tml-ref/optimized_preprocessing \
    jupyter notebook --ip 0.0.0.0 --no-browser --allow-root
```

## Problems found in the repositories

These problems are the things the agent has to get right, so they are also the test cases.

| Repository | Problem | Fix in the reference Dockerfile |
| --- | --- | --- |
| IPMix | No requirements file. | Versions chosen from the 2023 release date. |
| IPMix | `cifar.py` and `imagenet.py` call `.cuda()` directly. | None possible without changing code. Training needs a GPU. |
| IPMix | `models/ResNet/resnet.py`: `resnet18(num_classes)` and `resnet50(num_classes)` ignore `num_classes`, so the model always has 100 outputs, also on CIFAR-10. | None (code bug). The smoke test reports it. |
| FFB | `torch==1.13.1+cu116` is not on PyPI, so `pip install -r requirements.txt` fails. | torch installed first from the PyTorch index, then filtered out of the requirements. |
| FFB | `src/dataset.py` line 1 is a stray, unused `from tkinter import S`. `python:3.8-slim` has no Tk library, so every script crashes at import. | `apt-get install libtk8.6`. |
| FFB | `src/loss.py`: the `HSIC` and `PRLoss` losses call `.cuda()` directly, so `ffb_*_hsic.py` and `ffb_*_pr.py` need a GPU. | None possible without changing code. The smoke test runs ERM and DiffDP. |
| FFB | `folktables` is imported (ACS dataset) but missing from requirements. | Installed separately. |
| FFB | Scripts call `wandb.init()`, which asks for a login. | `WANDB_MODE=disabled`. |
| FFB | Scripts ignore `--data_path` and read `../datasets/<name>/raw` from the current directory. | `WORKDIR /workspace/src`. Mount the data at `/workspace/datasets`. |
| EP/BNP | No requirements file. | Versions chosen from the 2022 release date. |
| EP/BNP | `defense.py` calls `.cuda()` directly. | None possible without changing code. The defenses need a GPU. |
| UAP | `art==6.1` in requirements is the ASCII-art package. It clashes with the Adversarial Robustness Toolbox, which also installs a top-level `art` module. | Dropped. Only `adversarial-robustness-toolbox` is installed. |
| UAP | Pillow and scikit-learn are each pinned twice with different versions. | Kept the newer pin. |
| UAP | `torch==2.2.0` and `torchvision==0.16.0` conflict. | torchvision 0.17.0. |
| UAP | The code imports itself as a package named `uap`, and `train/*.py` import `models` from the repo root. | Repo copied to `/workspace/uap`, `PYTHONPATH=/workspace:/workspace/uap`. |
| UAP | `main.py` loads checkpoints and pickles from `/home/fazhong/studio/uap/...`. | None. Those files are not public. |
| UAP | `train/model_structure.get_model` lists about 45 networks, but most import names that the repo's `models/` package does not define. Of the 12 tested, only `resnet18` and `resnet34` build. | None (code bug). The smoke test reports which names work. |
| UAP | ART 1.17.1 does `from pkg_resources import packaging`, which setuptools 70 and later removed, so `import art.estimators` fails. | `setuptools<70`. |
| Certified Watermarks | No requirements file. | Versions chosen from the 2022 release date. scipy for the `*_certify.py` scripts. |
| Certified Watermarks | Each `Nets/*_models.py` ends with a call to `test()`, which runs a model with `.cuda()`. So every script stops at import on a machine without a GPU (`RuntimeError: Found no NVIDIA driver`), before any argument is read. | None possible without changing code. The smoke test makes `.cuda()` a no-op. |
| Certified Watermarks | Every train, test and attack loop calls `.cuda()` directly. | None possible without changing code. Real runs need a GPU. |
| Certified Watermarks | Every script downloads MNIST or CIFAR into `./data` when it starts, and each watermark builder (`watermarks/*.py`) downloads its dataset again. | None. Mount the data at `/workspace/data`. The smoke test uses small random stand-ins. |
| Certified Watermarks | Paths are relative to the current directory: `verdana.ttf` (text-overlay watermark) is read from it, and checkpoints are written to `./models`, which is not in the repository and which the scripts do not create (`torch.save` fails). | `WORKDIR /workspace` and `mkdir -p models`. |
| Certified Watermarks | `mnist_certify.py` was not updated like `cifar10_certify.py`: no `--times` option and no `certify()`, numpy or scipy, so it fails with `AttributeError: 'Namespace' object has no attribute 'times'`. | None (code bug). The smoke test reports it and runs `cifar10_certify.py` instead. |
| Certified Watermarks | `cifar100_certify.py` counts predictions in `classes = [0] * 11` for a 100-class model (`IndexError`), and also lacks `certify()`, numpy and scipy. | None (code bug). The smoke test reports it. |
| Certified Watermarks | `*_attack.py`: `--attack finetune` selects the fine-tuning data split, but the function is `test_fine_tune`, so it fails with `NameError`. `--attack fine_tune` runs, but fine-tunes on the first half of the training set, the half the watermarked model was trained on. | None (code bug). The smoke test reports the `NameError`. |
| Certified Watermarks | `certify()` fails with `UnboundLocalError` for epsilon 2.0 when `--times` is below 44. | None. The smoke test uses `--times 100`; the defaults are 1000 (CIFAR-10) and 100 (CIFAR-100). |
| Certified Watermarks | The `noise` watermark is drawn with `torch.randn` and no seed is set anywhere, so the attack and certify scripts rebuild a different noise watermark from the one the model was trained on. | None (code bug). Use `textoverlay` or `unrelated`, which are deterministic. |
| DeepLIFT | The library uses TensorFlow 1 graph APIs at the top level (`tf.Session`, `tf.placeholder`), which TensorFlow 2 only keeps under `tf.compat.v1`. The README says this version was tested with Keras 2.2.4 and TensorFlow 1.14.0. | TensorFlow 1.14.0 and Keras 2.2.4, so Python 3.7: TensorFlow 1.14 has no wheels for newer Python. |
| DeepLIFT | `setup.py` lists only numpy, but `deeplift/models.py` imports `yaml` and the Keras converter imports `h5py`. TensorFlow is an optional extra; Keras (needed to make and save the models it converts) is not listed. | `pyyaml`, `h5py`, `tensorflow` and `keras` installed explicitly. |
| DeepLIFT | TensorFlow 1.x does not import with protobuf 4. | `protobuf==3.19.6`. |
| DeepLIFT | The conversion tests write `.h5` files to the current directory. | Run the tests from a writable directory. The smoke test uses a scratch directory. |
| DeepLIFT | One test file imports `nose` (`nose.tools.raises`), which is not a dependency. | `nose` installed with `pytest`. Without it, the smoke test reports that one file as skipped. |
| Optimized Pre-Processing | No requirements file: the README names only CVXPY and Jupyter. The code is Python 2 (print statements in `DTools2.py` and `DTools3.py`; the notebooks' kernel is python2 2.7.13). | Python 2.7 on Ubuntu 20.04, versions from late 2017. cvxpy 0.4.11: the code uses the 0.4 API (`sum_entries`, `mul_elemwise`). |
| Optimized Pre-Processing | The Compas notebook solves with `solver='CBC'`, which cvxpy reaches through `cylp`, a C++ extension that builds against COIN-OR CBC and links zlib. | `coinor-libcbc-dev` and `zlib1g-dev`. Without zlib the build fails: `/usr/bin/ld: cannot find -lz`. |
| Optimized Pre-Processing | The `ecos` 2.0.7.post1 wheel on PyPI was built against a newer numpy than 1.13 (`module compiled against API version 0xc but this version of numpy is 0xb`). `import ecos` fails, and with it cvxpy's default solver, which the Adult notebook uses. | `ecos` built from source (`--no-binary ecos`) before the other packages. |
| Optimized Pre-Processing | The `run_classifiers_preprocessed.ipynb` notebooks import `DTools`, but the repository has only `DTools2.py` (Compas) and `DTools3.py` (Adult). | Copied to `DTools.py` in each folder. |
| Optimized Pre-Processing | The plot cell of both `run_classifiers_preprocessed.ipynb` notebooks uses results that the notebook never computes (`RF_mean1`, `LRdisc_mean2`, ...): the lines that make them are commented out, so in a fresh kernel the cell fails with `NameError`. | None (code bug). The smoke test reports it and runs the comparison with the notebook's own functions. |
| Optimized Pre-Processing | `Generate_*_Data.ipynb` write their CSVs to `../experiment_data*/`, over the results that the repository ships. | None. The smoke test works on a copy. |
| ProtoPNet | No requirements file: the README lists PyTorch, NumPy, cv2 and Augmentor, without versions. | `pytorch/pytorch:2.3.1` base image (Python 3.10, CUDA 12.1); numpy 1.26, OpenCV 4.10 (headless), Augmentor 0.2.12. |
| ProtoPNet | Every script calls `.cuda()` directly, and `main.py` wraps the model in `DataParallel` for multi-GPU training. | None possible without changing code. Real runs need an NVIDIA GPU. The smoke test makes `.cuda()` a no-op. |
| ProtoPNet | The backbones load ImageNet weights from `download.pytorch.org` when `main.py` builds the model (`pretrained=True`). | None. Real runs need the network. The smoke test gives the download random weights. |
| ProtoPNet | `img_aug.py` passes a relative output directory to Augmentor, which resolves it against each class's source folder. The first pipeline writes into `train_cropped/<class>/datasets/...`, the next finds no images there and stops with `IndexError: There are no images in the pipeline`, and `train_cropped_augmented/` stays empty. | `sed` makes the dataset path absolute. The smoke test reports the bug if an image does not fix it. |
| ProtoPNet | The scripts save whole models (`torch.save(model)`) and load them with `torch.load(path)`. torch 2.6 and later load weights only by default, so `run_pruning.py`, `global_analysis.py` and `local_analysis.py` fail there. | torch 2.3.1. The smoke test says so if a load fails this way. |
| ProtoPNet | Training settings (paths, backbone, prototype count, epochs) are module-level variables in `settings.py`, not arguments. | None. The smoke test writes its own `settings.py`. |
| ProtoPNet | `local_analysis.py` hard-codes the top `k = 50` classes (CUB has 200), so it stops at `torch.topk` on a dataset with fewer classes, after its most-activated-prototypes part. | None (code limitation). The smoke test reports it. |
| ProtoPNet | The README's data steps 3 and 4 (crop CUB with `bounding_boxes.txt`, split with `train_test_split.txt`) have no script in the repository, and `combine_models.ipynb` needs Jupyter, which is not a prerequisite. | None. Jupyter is not in the image. |
| Spectral Signatures | No requirements file, and the README names no packages. The code is TensorFlow 1 (`tf.contrib.slim`, `tf.Session`, `tf.placeholder`); `tf.contrib` does not exist in TensorFlow 2. TensorFlow 1.15 on PyPI has wheels only for Python 3.7 and older. | NVIDIA's TensorFlow 1 container: TensorFlow 1.15.5, Python 3.8, CUDA 12.1. |
| Spectral Signatures | `config.json` reads CIFAR-10 from `/scratch/datasets/cifar10`, a path on the authors' machines, and no script downloads it. | None. Mount the data at that path. The smoke test writes random stand-ins and its own config. |
| Spectral Signatures | Paths are relative to the current directory: the default config (`-c config.json`), the output directory (`output/`) and `job_result.json`. | `WORKDIR /app`. The smoke test runs the scripts from a scratch directory with `-c`. |
| Spectral Signatures | `dataset_input.py` hard-codes five training files of 10,000 images, and counts the poisoned images left as the indices at or above `50000 - poison_eps`. | None (code limitation). The CIFAR-10 files fit. The smoke test writes stand-ins of the same size. |

## Compare against the pipeline

Compare outcomes, not Dockerfile text: two different Dockerfiles can both be correct.
`scripts/evaluate.py` does the comparison for every repository in `repos.txt`:

```bash
references/run.sh all                              # the reference images, once
uv run python -m scripts.evaluate                  # the pipeline's template step (no LLM)
uv run python -m scripts.evaluate --agent ffb      # the full agent on one repository
uv run python -m scripts.evaluate --jobs 3         # 3 repositories at the same time, a log for each
```

It checks:

1. The pipeline's image builds.
2. Python major.minor and the torch / torchvision versions match the reference image (`+cpu` / `+cuNNN` suffixes ignored).
3. The same `smoke.py` passes in the pipeline's image, without network.

Results: `runs/eval/results.md` and `runs/eval/results.json`. `uv run python -m scripts.save_results` keeps them here, one file per model: `results-<date>-<model>.md` (the template rows and that model's rows) and `results-<date>-<model>-packages.csv`, with the run logs in `results-<date>/`.

The smoke scripts assume the repository is at `/workspace` (`/workspace/uap` for UAP, which imports itself as the package `uap`) and, for FFB, that the scripts are in `/workspace/src`. The DeepLIFT smoke test finds the repository at `/workspace` or `/workspace/deeplift`, and uses an installed `deeplift` package if there is one, else that code.
The Optimized Pre-Processing, ProtoPNet and Spectral Signatures smoke tests look for the repository's files in the current directory, `/app` (the reference image), `/workspace` and similar places, then search the file system, so any layout works. The Optimized Pre-Processing test runs under Python 2 and 3, so a Python 3 image fails with a clear message. The Spectral Signatures test fails with a clear message on TensorFlow 2.

**Package comparison for images on a framework base image.** Two references start from a large framework image, so their `pip list` also has the base image's own packages, which the repository does not use:

- ProtoPNet: `pytorch/pytorch`, a conda image (111 packages: conda and its tools, IPython, hypothesis and others).
- Spectral Signatures: NVIDIA's TensorFlow container (171 packages: RAPIDS (`cudf`, `cuml`, `cugraph`, `dask`), Horovod, DALI, TensorRT, JupyterLab, xgboost and others).

Against them, a pipeline image built from `python:3.x` with pip scores a low "same" percentage even when every package the code imports matches. For these two, compare the framework version and the packages in the "different version" list rather than the percentage.

**Versions for the TensorFlow repositories.** The version check compares Python, torch and torchvision only. For DeepLIFT and Spectral Signatures, the TensorFlow version is in the package comparison. For Spectral Signatures, Python 3.8 with TensorFlow 1.15 exists only in NVIDIA's builds. A pipeline image with Python 3.7 and `tensorflow==1.15.5` from PyPI is also a correct answer, but its Python cell shows a mismatch: check the smoke test result.
