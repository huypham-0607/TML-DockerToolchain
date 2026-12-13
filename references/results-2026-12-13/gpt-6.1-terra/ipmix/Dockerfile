FROM python:3.10-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /workspace
RUN pip install --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple torch==2.7.1 torchvision==0.22.1
RUN pip install 'numpy==1.26.4' 'Pillow==9.5.0' 'cvxpy==1.5.4'
COPY . /workspace
CMD ["bash"]
