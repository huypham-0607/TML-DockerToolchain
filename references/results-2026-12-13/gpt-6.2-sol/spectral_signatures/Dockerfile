FROM python:3.7-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /workspace
RUN python -m pip install --prefer-binary \
    setuptools==67.8.0 tensorflow==1.15.5 protobuf==3.19.6 \
    h5py==2.10.0 numpy==1.18.5 scipy==1.7.3 tqdm==4.67.1 \
    && python -m pip check
COPY *.py config.json README.md LICENSE ./
CMD ["bash"]
