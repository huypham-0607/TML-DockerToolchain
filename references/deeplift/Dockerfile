# DeepLIFT: https://github.com/kundajelab/deeplift (commit 0201a21, version 0.6.13.0)
# The README says this version was tested with Keras 2.2.4 and TensorFlow 1.14.0, and setup.py lists
# only numpy. TensorFlow 1.14 has wheels up to Python 3.7, so the image is Python 3.7; numpy 1.16,
# h5py 2.10 and protobuf 3.19 are from the same period (TensorFlow 1.x does not import with protobuf 4).
# pytest and nose: the repository's tests (tests/; one file imports nose.tools).
# Debian bookworm: bullseye reached end of life in August 2026 and its security packages 404.
# CPU only: TensorFlow 1.14 GPU needs the separate tensorflow-gpu package and CUDA 10.0.
FROM python:3.7-slim-bookworm
ENV KERAS_BACKEND=tensorflow TF_CPP_MIN_LOG_LEVEL=2 MPLBACKEND=Agg
RUN apt-get update && \
    apt-get install -y --no-install-recommends git libgomp1 && \
    rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir \
    numpy==1.16.6 protobuf==3.19.6 h5py==2.10.0 tensorflow==1.14.0 keras==2.2.4
RUN pip install --no-cache-dir \
    pyyaml==5.4.1 matplotlib==3.3.4 pytest==6.2.5 nose==1.3.7
WORKDIR /workspace
RUN git clone https://github.com/kundajelab/deeplift . && \
    git checkout 0201a218965a263b9dd353099feacbb6f6db0051 && \
    pip install --no-cache-dir --no-deps .
CMD ["bash"]
