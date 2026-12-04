FROM python:3.7-slim-bullseye
ENV KERAS_BACKEND=tensorflow TF_CPP_MIN_LOG_LEVEL=2 MPLBACKEND=Agg
RUN apt-get update && \
    apt-get install -y --no-install-recommends git libgomp1 && \
    rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir \
    numpy==1.16.6 protobuf==3.19.6 h5py==2.10.0 tensorflow==1.14.0 keras==2.2.4
RUN pip install --no-cache-dir \
    pyyaml==5.4.1 matplotlib==3.3.4 pytest==6.2.5 nose==1.3.7
WORKDIR /workspace
RUN git clone https://github.com/kundajelab/deeplift . && \
    git checkout 0201a218965a263b9dd353099feacbb6f6db0051 && \
    pip install --no-cache-dir --no-deps .
CMD ["bash"]
