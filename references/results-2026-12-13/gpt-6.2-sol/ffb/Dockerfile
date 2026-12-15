FROM python:3.8-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 WANDB_MODE=disabled MPLBACKEND=Agg
RUN apt-get update && apt-get install -y --no-install-recommends build-essential git libtk8.6 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /workspace
ARG TORCH_VARIANT=cpu
RUN python -m pip install --no-deps --index-url "https://download.pytorch.org/whl/${TORCH_VARIANT}" \
    "torch==1.13.1+${TORCH_VARIANT}" "torchvision==0.14.1+${TORCH_VARIANT}" "torchaudio==0.13.1+${TORCH_VARIANT}"
COPY requirements.txt /tmp/requirements-original.txt
RUN grep -vE '^(torch|torchvision|torchaudio)==' /tmp/requirements-original.txt > /tmp/requirements.txt \
    && python -m pip install -r /tmp/requirements.txt folktables==0.0.12 matplotlib==3.7.5 seaborn==0.12.2 \
    && python -m pip check
COPY src/ /workspace/src/
COPY benchmark/ /workspace/benchmark/
COPY datasets/ /workspace/datasets/
COPY tutorial/ /workspace/tutorial/
COPY img/ /workspace/img/
COPY readme.md LICENSE requirements.txt /workspace/
WORKDIR /workspace/src
CMD ["bash"]
