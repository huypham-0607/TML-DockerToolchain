FROM python:2.7-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 DEBIAN_FRONTEND=noninteractive

RUN (apt-get update || (sed -i -e 's|http://deb.debian.org/debian|http://archive.debian.org/debian|' \
        -e 's|http://security.debian.org/debian-security|http://archive.debian.org/debian-security|' \
        /etc/apt/sources.list && apt-get -o Acquire::Check-Valid-Until=false update)) && \
    apt-get install -y --no-install-recommends \
        build-essential git gfortran libatlas-base-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

RUN pip install "pip==20.3.4" "setuptools<45" "wheel"

# Python 2.7 scientific stack. Note: the bundled pip 20.x on py2.7 cannot see
# packages whose Requires-Python metadata excludes 2.7 (a py2.7 version-compare
# bug), which hides pandas 0.25.x and matplotlib 3.x. We therefore pin to the
# last py2.7-visible cp27 wheels: pandas 0.24.2, matplotlib 2.2.5. cvxpy is
# left unpinned so pip picks the last py2.7 release (1.x), matching the 1.0-era
# cvxpy API used by the code (kl_div, sum_entries, mul_elemwise).
RUN pip install \
        numpy==1.16.6 \
        scipy==1.2.3 \
        pandas==0.24.2 \
        matplotlib==2.2.5 \
        scikit-learn==0.21.3 \
        seaborn==0.9.0 \
        tqdm \
    && pip install cvxpy \
    && pip install "jupyter==1.0.0" "notebook==5.7.15"

COPY . /workspace
CMD ["bash"]