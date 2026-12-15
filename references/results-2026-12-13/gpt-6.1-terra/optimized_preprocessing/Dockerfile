FROM python:2.7-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 DEBIAN_FRONTEND=noninteractive MPLBACKEND=Agg
RUN (apt-get update || (sed -i -e 's|http://deb.debian.org/debian|http://archive.debian.org/debian|' -e 's|http://security.debian.org/debian-security|http://archive.debian.org/debian-security|' -e '/-updates/d' /etc/apt/sources.list && apt-get -o Acquire::Check-Valid-Until=false update)) && apt-get install -y --no-install-recommends build-essential gfortran libblas-dev liblapack-dev swig && rm -rf /var/lib/apt/lists/*
WORKDIR /workspace
RUN pip install --upgrade 'pip==20.3.4' 'setuptools<45' 'wheel<0.38' && pip install 'numpy==1.16.6' 'scipy==1.2.3' 'pandas==0.24.2' 'scikit-learn==0.20.4' 'matplotlib==2.2.5' 'seaborn==0.9.1' 'tqdm==4.64.1' 'python-dateutil==2.8.2' 'Send2Trash==1.8.0' 'notebook==5.7.16' && pip install 'ecos==2.0.7.post1' 'scs==2.1.2' 'CVXcanon==0.0.23.4' 'cvxpy==0.4.11'
COPY . /workspace
RUN ln -s DTools3.py Adult/code/DTools.py && ln -s DTools2.py compas/code/DTools.py
CMD ["bash"]
