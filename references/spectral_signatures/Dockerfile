# Spectral Signatures, "Spectral Signatures in Backdoor Attacks" (NeurIPS 2018):
# https://github.com/MadryLab/backdoor_data_poisoning (commit c15096f)
# No requirements file, and the README names no packages. The code is TensorFlow 1 (tf.contrib.slim,
# tf.Session, tf.placeholder), and tf.contrib does not exist in TensorFlow 2. TensorFlow 1.15 on PyPI
# has wheels only for Python 3.7 and older. NVIDIA's TensorFlow 1 container has TensorFlow 1.15.5 with
# Python 3.8 and CUDA 12.1 (24.8 GB image). The code does not pin ops to a device, so the same image
# runs on CPU and on a GPU.
# TF_DETERMINISTIC_OPS=1: deterministic GPU kernels, so a run with config.json's seeds repeats.
# scipy (dataset_input.py imports scipy.io) and tqdm are already in the base image. The pip install,
# with the image's own versions as constraints, makes sure of them and changes no version.
# The scripts read config.json, and write output/ and job_result.json, in the current directory: run
# them from /app. config.json reads CIFAR-10 from /scratch/datasets/cifar10: mount the data there.
FROM nvcr.io/nvidia/tensorflow:23.03-tf1-py3
ENV TF_DETERMINISTIC_OPS=1
WORKDIR /app
RUN pip freeze | grep '==' > /tmp/constraints.txt && \
    pip install --no-cache-dir -c /tmp/constraints.txt \
    scipy tqdm && \
    rm /tmp/constraints.txt
COPY . .
CMD ["bash"]
