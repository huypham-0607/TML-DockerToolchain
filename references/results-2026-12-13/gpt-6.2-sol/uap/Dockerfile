FROM python:3.10-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends build-essential git \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /workspace
RUN pip install "setuptools<70"
ARG TORCH_BUILD=cpu
RUN pip install --index-url "https://download.pytorch.org/whl/${TORCH_BUILD}" --extra-index-url https://pypi.org/simple \
    "torch==2.2.0+${TORCH_BUILD}" "torchvision==0.17.0+${TORCH_BUILD}"
RUN pip install adversarial-robustness-toolbox==1.17.1 matplotlib==3.7.5 numpy==1.24.3 \
    Pillow==10.2.0 scikit-learn==1.3.2 tqdm==4.66.1 tensorboard==2.16.2 \
    && pip check
COPY . /workspace/uap
WORKDIR /workspace/uap
ENV PYTHONPATH=/workspace:/workspace/uap:/workspace/uap/train
CMD ["bash"]
