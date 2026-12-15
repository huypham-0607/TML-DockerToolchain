FROM --platform=linux/amd64 python:3.7-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 DEBIAN_FRONTEND=noninteractive
WORKDIR /workspace
RUN pip install "setuptools<70"
RUN pip install "tensorflow==1.15.5" "protobuf<3.20" "h5py<3" "numpy<1.19" "scipy<1.6" tqdm
COPY . /workspace
CMD ["bash"]
