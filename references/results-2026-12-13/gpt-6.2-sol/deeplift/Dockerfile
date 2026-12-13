FROM python:3.7-slim
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    KERAS_BACKEND=tensorflow \
    MPLBACKEND=Agg \
    OMP_NUM_THREADS=1 \
    TF_NUM_INTRAOP_THREADS=1 \
    TF_NUM_INTEROP_THREADS=1
WORKDIR /workspace/deeplift
RUN python -m pip install "setuptools==67.8.0" "wheel==0.41.3" \
    && python -m pip install \
        "tensorflow==1.14.0" "tensorboard==1.14.0" \
        "keras==2.2.4" "keras-applications==1.0.8" "keras-preprocessing==1.1.2" \
        "numpy==1.19.5" "scipy==1.4.1" "protobuf==3.19.6" \
        "h5py==2.10.0" "Werkzeug==0.16.1" "PyYAML==6.0.1" \
        "matplotlib==3.5.3" "nose==1.3.7" "pytest==7.4.4" "simdna==0.4.3.2"
COPY . .
RUN python -m pip install --no-deps -e . && python -m pip check
CMD ["bash"]