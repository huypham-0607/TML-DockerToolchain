FROM python:3.8-slim
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
RUN apt-get update && \
    apt-get install -y --no-install-recommends git && \
    rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir --index-url $TORCH_INDEX_URL --extra-index-url https://pypi.org/simple \
    torch==1.11.0 torchvision==0.12.0 numpy==1.22.4 Pillow==9.1.1 && \
    pip install --no-cache-dir scipy==1.8.1
WORKDIR /workspace
RUN git clone https://github.com/arpitbansal297/Certified_Watermarks . && \
    git checkout 411e00e66529bcfbffd8238539bb243258e3168a && \
    mkdir -p models
CMD ["bash"]
