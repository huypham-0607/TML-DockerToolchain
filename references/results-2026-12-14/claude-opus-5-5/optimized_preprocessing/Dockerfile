FROM --platform=linux/amd64 python:2.7-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 DEBIAN_FRONTEND=noninteractive PIP_DISABLE_PIP_VERSION_CHECK=1 MPLBACKEND=Agg
RUN (apt-get update || (sed -i -e 's|http://deb.debian.org/debian|http://archive.debian.org/debian|' -e 's|http://security.debian.org/debian-security|http://archive.debian.org/debian-security|' -e '/-updates/d' /etc/apt/sources.list && apt-get -o Acquire::Check-Valid-Until=false update)) \
    && apt-get install -y --no-install-recommends build-essential libopenblas-dev liblapack-dev libtk8.6 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /workspace
RUN pip install "setuptools<45" wheel
# Scientific stack (last Python-2.7 releases)
RUN pip install numpy==1.16.6 scipy==1.2.3 pandas==0.24.2 matplotlib==2.2.5 seaborn==0.9.1 \
    scikit-learn==0.20.4 tqdm==4.64.1
# Legacy CVXPY 0.4 API (sum_entries, mul_elemwise, Variable(m, n)) used by DTools*.py
RUN pip install ecos==2.0.7.post1 scs==2.1.2 multiprocess==0.70.11.1 fastcache==1.1.0 toolz==0.10.0 six CVXcanon==0.1.1 \
    && pip install cvxpy==0.4.11
# Jupyter (the README runs everything as notebooks); all pins are Python-2.7 compatible
RUN pip install tornado==5.1.1 pyzmq==19.0.2 ipython==5.10.0 prompt-toolkit==1.0.18 traitlets==4.3.3 \
    jupyter-core==4.6.3 jupyter-client==5.3.5 ipykernel==4.10.1 nbformat==4.4.0 nbconvert==5.6.1 \
    notebook==5.7.16 ipython-genutils==0.2.0 Send2Trash==1.5.0 terminado==0.8.3 prometheus-client==0.12.0
COPY . /workspace
CMD ["bash"]
