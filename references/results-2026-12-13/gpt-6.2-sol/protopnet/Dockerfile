FROM python:3.10-slim

ARG PYTORCH_VARIANT=cpu
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 MPLBACKEND=Agg
WORKDIR /workspace

RUN python -m pip install --upgrade pip==25.3
RUN python -m pip install --index-url https://download.pytorch.org/whl/${PYTORCH_VARIANT} \
    --extra-index-url https://pypi.org/simple \
    torch==2.7.1+${PYTORCH_VARIANT} torchvision==0.22.1+${PYTORCH_VARIANT}
RUN python -m pip install Augmentor==0.2.12 Pillow==11.3.0 \
    opencv-python-headless==4.11.0.86 matplotlib==3.10.3 numpy==1.26.4 \
    && python -m pip check

COPY . /workspace
CMD ["bash"]
