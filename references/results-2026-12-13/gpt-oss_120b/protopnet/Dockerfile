FROM python:3.10-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends build-essential git \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /workspace
RUN pip install "setuptools<70"
RUN pip install --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple "torch" "torchvision"
RUN pip freeze | grep -iE '^(torch|torchvision|torchaudio)==' > /tmp/torch-constraints.txt
RUN for p in Augmentor Pillow opencv-python-headless matplotlib numpy; do pip install "$p" -c /tmp/torch-constraints.txt || echo "could not install $p (guessed from imports)"; done
ENV TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
COPY . /workspace
CMD ["bash"]
