FROM python:2.7-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 DEBIAN_FRONTEND=noninteractive MPLBACKEND=Agg
RUN (apt-get update || (sed -i -e 's|http://deb.debian.org/debian|http://archive.debian.org/debian|' -e 's|http://security.debian.org/debian-security|http://archive.debian.org/debian-security|' -e '/-updates/d' /etc/apt/sources.list && apt-get -o Acquire::Check-Valid-Until=false update)) && apt-get install -y --no-install-recommends build-essential git gfortran libopenblas-dev liblapack-dev \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /workspace
RUN pip install "setuptools<45" wheel
# cvxpy 0.4.x API (Variable(rows, cols)) is used by DTools*.py; Python 2.7 era pins
RUN pip install numpy==1.16.6 scipy==1.2.3 pandas==0.24.2 matplotlib==2.2.5 seaborn==0.9.1 scikit-learn==0.20.4 tqdm==4.64.1
RUN pip install --no-build-isolation ecos==2.0.7.post1 scs==2.1.2 multiprocess fastcache six toolz cvxopt==1.2.5 CVXcanon==0.1.1 \
    && pip install --no-build-isolation --no-deps cvxpy==0.4.11
# Jupyter for the notebooks (Python 2 compatible versions)
RUN pip install --only-binary :all: "notebook==5.7.16" "ipykernel==4.10.1" "jupyter_client==5.3.5" "tornado==5.1.1" "pyzmq<20" "Send2Trash<1.6" \
    || pip install --no-build-isolation "notebook==5.7.16" "ipykernel==4.10.1" "jupyter_client==5.3.5" "tornado==5.1.1" "pyzmq<20" "Send2Trash<1.6"
COPY . /workspace
CMD ["bash"]
