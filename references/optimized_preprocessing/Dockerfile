# Optimized Pre-Processing for Discrimination Prevention (NIPS 2017):
# https://github.com/fair-preprocessing/nips2017 (commit 8b29775)
# The code is Python 2.7: DTools*.py use print statements, and the notebooks' kernel is python2 2.7.13.
# The README lists only CVXPY and Jupyter. Versions are from late 2017: cvxpy 0.4.11 (the code uses the
# 0.4 API: sum_entries, mul_elemwise), numpy 1.13, pandas 0.20, scikit-learn 0.19, notebook 5.7.
# cylp + coinor-libcbc-dev: the Compas notebook solves with solver='CBC'. cylp links against zlib:
#   without zlib1g-dev its build fails with "/usr/bin/ld: cannot find -lz".
# ecos is built from source against numpy 1.13, before the other packages. Its PyPI wheel was built
#   against a newer numpy ("module compiled against API version 0xc but this version of numpy is 0xb"),
#   so `import ecos` fails, and with it cvxpy's default solver, which the Adult notebook uses.
# The notebooks import `DTools`, but the repository ships DTools2.py (Compas) and DTools3.py (Adult).
FROM ubuntu:20.04
ENV DEBIAN_FRONTEND=noninteractive MPLBACKEND=Agg
WORKDIR /app
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    python2.7 python2.7-dev build-essential pkg-config \
    libblas-dev liblapack-dev coinor-libcbc-dev zlib1g-dev \
    curl ca-certificates && \
    ln -sf /usr/bin/python2.7 /usr/local/bin/python && \
    rm -rf /var/lib/apt/lists/*
RUN curl -fsSL https://bootstrap.pypa.io/pip/2.7/get-pip.py | python - \
    pip==20.3.4 setuptools==44.1.1 wheel==0.37.1
RUN pip install --no-cache-dir numpy==1.13.3 scipy==0.19.1
RUN pip install --no-cache-dir --no-build-isolation --no-binary ecos ecos==2.0.7.post1
RUN pip install --no-cache-dir \
    pandas==0.20.3 python-dateutil==2.8.2 pytz==2017.2 six==1.16.0 \
    scikit-learn==0.19.1 seaborn==0.8.1 tqdm==4.19.4 \
    matplotlib==2.0.2 cycler==0.10.0 pyparsing==2.4.7 functools32==3.2.3.post2 subprocess32==3.5.4 \
    cvxpy==0.4.11 CVXcanon==0.1.1 ecos==2.0.7.post1 scs==1.2.7 cylp==0.9.0 \
    fastcache==1.1.0 multiprocess==0.70.5 dill==0.2.7.1 toolz==0.10.0 \
    notebook==5.7.16 ipykernel==4.10.1 ipython==5.10.0 nbconvert==5.6.1 nbformat==4.4.0 \
    jupyter-client==5.3.5 jupyter-core==4.6.3 traitlets==4.3.3 tornado==5.1.1 pyzmq==19.0.2 \
    prompt-toolkit==1.0.18 pygments==2.5.2 pexpect==4.8.0 ptyprocess==0.7.0 pickleshare==0.7.5 \
    simplegeneric==0.8.1 decorator==4.4.2 backports.shutil-get-terminal-size==1.0.0 \
    pathlib2==2.3.7.post1 scandir==1.10.0 wcwidth==0.2.13 backports.functools-lru-cache==1.6.6 \
    enum34==1.1.10 ipython-genutils==0.2.0 futures==3.3.0 singledispatch==3.7.0 backports-abc==0.5 \
    Send2Trash==1.8.0 terminado==0.8.3 prometheus-client==0.12.0 ipaddress==1.0.23 typing==3.10.0.0 \
    Jinja2==2.11.3 MarkupSafe==1.1.1 mistune==0.8.4 bleach==3.3.0 webencodings==0.5.1 packaging==20.9 \
    defusedxml==0.7.1 testpath==0.4.4 pandocfilters==1.5.0 entrypoints==0.3 \
    jsonschema==3.2.0 attrs==21.4.0 pyrsistent==0.16.1 importlib-metadata==2.1.3 zipp==1.2.0 \
    configparser==4.0.2 contextlib2==0.6.0.post1
COPY . .
RUN cp compas/code/DTools2.py compas/code/DTools.py && \
    cp Adult/code/DTools3.py Adult/code/DTools.py
CMD ["bash"]
