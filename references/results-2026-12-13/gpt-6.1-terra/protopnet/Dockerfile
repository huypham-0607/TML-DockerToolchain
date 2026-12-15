FROM python:3.10-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 DEBIAN_FRONTEND=noninteractive \
    TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
WORKDIR /workspace
RUN pip install --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple \
    torch==2.7.1 torchvision==0.22.1
RUN pip install 'numpy==1.26.4' 'opencv-python-headless<4.12' Pillow matplotlib Augmentor notebook ipykernel
COPY . /workspace
CMD ["bash"]
