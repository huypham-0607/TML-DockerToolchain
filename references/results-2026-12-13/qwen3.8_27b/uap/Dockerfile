FROM python:3.10-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends build-essential git \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /workspace
RUN pip install "setuptools<70"
RUN pip install --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple "torch==2.2.0" "torchvision==0.17.*"
RUN pip freeze | grep -iE '^(torch|torchvision|torchaudio)==' > /tmp/torch-constraints.txt
RUN printf '%s\n' 'adversarial_robustness_toolbox==1.17.1' 'matplotlib==3.7.5' 'numpy==1.24.3' 'Pillow==10.2.0' 'scikit_learn==1.3.2' 'torch==2.2.0' 'torchvision==0.16.0' 'tqdm==4.66.1' 'tensorboard' > /tmp/requirements-src-0.txt
RUN grep -viE '^\s*(torch|torchvision|torchaudio)\s*($|[=<>!~;\[])' /tmp/requirements-src-0.txt > /tmp/requirements-0.txt; pip install -r /tmp/requirements-0.txt -c /tmp/torch-constraints.txt
COPY . /workspace/uap
WORKDIR /workspace/uap
RUN ln -sf /workspace/uap/train/model_structure.py /workspace/model_structure.py \
    && ln -sf /workspace/uap/train/train_cifar10.py /workspace/train_cifar10.py \
    && ln -sf /workspace/uap/train/train_cifar10_multilabel.py /workspace/train_cifar10_multilabel.py
ENV PYTHONPATH=/workspace:/workspace/uap
CMD ["bash"]