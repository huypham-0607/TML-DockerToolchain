FROM python:3.8-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 DEBIAN_FRONTEND=noninteractive WANDB_MODE=disabled
RUN apt-get update && apt-get install -y --no-install-recommends build-essential git libtk8.6 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /workspace
RUN pip install "setuptools<70"
RUN pip install --index-url https://download.pytorch.org/whl/cu116 --extra-index-url https://pypi.org/simple "torch==1.13.1" "torchvision==0.14.1" "torchaudio==0.13.1"
RUN pip freeze | grep -iE '^(torch|torchvision|torchaudio)==' > /tmp/torch-constraints.txt
COPY requirements.txt /tmp/requirements-src-0.txt
RUN grep -viE '^\s*(torch|torchvision|torchaudio)\s*($|[=<>!~;\[])' /tmp/requirements-src-0.txt > /tmp/requirements-0.txt; pip install -r /tmp/requirements-0.txt -c /tmp/torch-constraints.txt
RUN for p in folktables matplotlib seaborn; do pip install "$p" -c /tmp/torch-constraints.txt || echo "could not install $p (guessed from imports)"; done
COPY . /workspace
CMD ["bash"]
