FROM python:2.7-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 DEBIAN_FRONTEND=noninteractive
RUN (apt-get update || (sed -i -e 's|http://deb.debian.org/debian|http://archive.debian.org/debian|' -e 's|http://security.debian.org/debian-security|http://archive.debian.org/debian-security|' -e '/-updates/d' /etc/apt/sources.list && apt-get -o Acquire::Check-Valid-Until=false update)) && apt-get install -y --no-install-recommends build-essential git \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /workspace
RUN pip install "setuptools<70"
RUN for p in DTools cvxpy matplotlib numpy pandas scipy seaborn scikit-learn tqdm; do pip install "$p" || echo "could not install $p (guessed from imports)"; done
COPY . /workspace
CMD ["bash"]
