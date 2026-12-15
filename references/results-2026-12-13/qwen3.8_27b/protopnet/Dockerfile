FROM python:3.10-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends build-essential git \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /workspace
# The code calls torch.utils.model_zoo.load_url(..., model_dir=...) which was
# removed in torch 2.0, so pin a torch 1.x (CPU build; no GPU on this host).
RUN pip install --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple \
    "torch==1.13.1+cpu" "torchvision==0.14.1+cpu"
RUN pip install "numpy<2" "Pillow" "opencv-python-headless" "matplotlib" "Augmentor"
COPY . /workspace
CMD ["bash"]