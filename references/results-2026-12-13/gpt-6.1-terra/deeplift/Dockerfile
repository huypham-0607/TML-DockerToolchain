FROM python:3.7-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 KERAS_BACKEND=tensorflow MPLBACKEND=Agg
WORKDIR /workspace/deeplift
RUN pip install 'setuptools<70' \
    && pip install 'numpy==1.18.5' 'tensorflow==1.14.0' 'protobuf==3.20.3' 'h5py==2.10.0' 'keras==2.2.4' 'scipy==1.7.3' 'matplotlib==3.5.3' 'nose==1.3.7' 'pytest==7.4.4' 'PyYAML==6.0.1'
COPY . /workspace/deeplift
RUN pip install --no-deps -e .
CMD ["bash"]
