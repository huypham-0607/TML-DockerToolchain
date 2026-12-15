FROM python:2.7-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 DEBIAN_FRONTEND=noninteractive
RUN (apt-get update || (sed -i -e 's|http://deb.debian.org/debian|http://archive.debian.org/debian|' -e 's|http://security.debian.org/debian-security|http://archive.debian.org/debian-security|' -e '/-updates/d' /etc/apt/sources.list && apt-get -o Acquire::Check-Valid-Until=false update)) && apt-get install -y --no-install-recommends build-essential git libtk8.6 tk-dev && rm -rf /var/lib/apt/lists/*
WORKDIR /workspace
RUN pip install "setuptools<70"
RUN pip install --no-build-isolation "cvxpy<1.0" "numpy<1.17" "pandas<0.25" "scipy<1.3" "matplotlib<3.0" "seaborn<0.11" "scikit-learn<0.21" tqdm || echo "failed to install some packages"
COPY . /workspace
CMD ["bash"]
