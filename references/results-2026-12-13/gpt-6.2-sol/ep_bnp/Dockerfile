FROM python:3.10-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /workspace

# Use --build-arg PYTORCH_VARIANT=cu126 for a compatible NVIDIA host.
ARG PYTORCH_VARIANT=cpu
RUN python -m pip install --upgrade "pip==25.3" && \
    python -m pip install --index-url "https://download.pytorch.org/whl/${PYTORCH_VARIANT}" \
    --extra-index-url https://pypi.org/simple \
    "torch==2.7.1+${PYTORCH_VARIANT}" "torchvision==0.22.1+${PYTORCH_VARIANT}"
RUN python -m pip install "torchattacks==3.5.1" "tqdm==4.67.1" && python -m pip check

COPY . /workspace
CMD ["bash"]
