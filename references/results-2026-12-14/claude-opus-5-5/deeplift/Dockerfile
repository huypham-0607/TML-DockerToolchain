FROM --platform=linux/amd64 python:3.7-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 DEBIAN_FRONTEND=noninteractive KERAS_BACKEND=tensorflow
RUN apt-get update && apt-get install -y --no-install-recommends build-essential git \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /workspace
RUN pip install "setuptools<70"
RUN pip install "numpy==1.16.6" "tensorflow==1.14.0" "protobuf<3.20" "h5py<3" "keras==2.2.4" pytest
RUN pip freeze | grep -iE '^(numpy|tensorflow|protobuf|h5py|keras)==' > /tmp/framework-constraints.txt
RUN for p in matplotlib nose simdna PyYAML; do pip install "$p" -c /tmp/framework-constraints.txt || echo "could not install $p (guessed from imports)"; done
COPY . /workspace
RUN pip install -e .
CMD ["bash"]
