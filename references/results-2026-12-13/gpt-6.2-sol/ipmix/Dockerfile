FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /workspace

# Set to cu126 when building for a compatible NVIDIA GPU host.
ARG TORCH_CHANNEL=cpu
RUN python -m pip install --index-url "https://download.pytorch.org/whl/${TORCH_CHANNEL}" \
      --extra-index-url https://pypi.org/simple \
      "torch==2.7.1+${TORCH_CHANNEL}" "torchvision==0.22.1+${TORCH_CHANNEL}"
RUN python -m pip install "numpy==1.26.4" "Pillow==11.3.0" "cvxpy==1.6.5" \
    && python -m pip check

COPY . /workspace
CMD ["bash"]
