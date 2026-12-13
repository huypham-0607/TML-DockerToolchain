# Pipeline vs reference: agent (gpt-6.2-sol) and template (saved 2026-12-13)

| Repo | Mode | Builds | Python | torch | torchvision | Packages vs reference | Smoke test | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ipmix | template | ✅ | 3.10 ✅ | 2.14.1 (ref 2.0.1) | 0.29.2 (ref 0.15.2) | 8/17 same (47%) | ✅ pass | built |
| ipmix | agent (gpt-6.2-sol) | ✅ | 3.10 ✅ | 2.7.1 (ref 2.0.1) | 0.22.1 (ref 0.15.2) | 8/17 same (47%) | ✅ pass | built in 1 build attempt(s) |
| ffb | template | ✅ | 3.8 ✅ | 1.13.1 ✅ | 0.14.1 ✅ | 40/40 same (100%) | ✅ pass | built |
| ffb | agent (gpt-6.2-sol) | ✅ | 3.8 ✅ | 1.13.1 ✅ | 0.14.1 ✅ | 40/40 same (100%) | ✅ pass | built in 2 build attempt(s) |
| ep_bnp | template | ✅ | 3.10 (ref 3.8) | 2.14.1 (ref 1.12.1) | 0.29.2 (ref 0.13.1) | 5/14 same (35%) | ✅ pass | built |
| ep_bnp | agent (gpt-6.2-sol) | ✅ | 3.10 (ref 3.8) | 2.7.1 (ref 1.12.1) | 0.22.1 (ref 0.13.1) | 5/14 same (35%) | ✅ pass | built in 2 build attempt(s) |
| uap | template | ✅ | 3.10 (ref 3.8) | 2.2.0 ✅ | 0.17.0 ✅ | 16/35 same (45%) | ✅ pass | built |
| uap | agent (gpt-6.2-sol) | ✅ | 3.10 (ref 3.8) | 2.2.0 ✅ | 0.17.0 ✅ | 16/35 same (45%) | ✅ pass | built in 2 build attempt(s) |
| cert_watermark | template | ✅ | 3.10 (ref 3.8) | 2.14.1 (ref 1.11.0) | 0.29.2 (ref 0.12.0) | 0/11 same (0%) | ✅ pass | built |
| cert_watermark | agent (gpt-6.2-sol) | ✅ | 3.10 (ref 3.8) | 2.7.1 (ref 1.11.0) | 0.22.1 (ref 0.12.0) | 0/11 same (0%) | ✅ pass | built in 2 build attempt(s) |
| deeplift | template | ✅ | 3.7 ✅ | n/a | n/a | 32/41 same (78%) | ✅ pass | built |
| deeplift | agent (gpt-6.2-sol) | ✅ | 3.7 ✅ | n/a | n/a | 31/41 same (75%) | ✅ pass | built in 2 build attempt(s) |
| optimized_preprocessing | template | ✅ | 2.7 ✅ | n/a | n/a | 10/72 same (13%) | ❌ fail | built; smoke: ImportError: No module named cvxpy |
| optimized_preprocessing | agent (gpt-6.2-sol) | ✅ | 3.11 (ref 2.7) | n/a | n/a | 2/72 same (2%) | ❌ fail | built in 1 build attempt(s); smoke: FAIL: this image runs Python 3.11, but the repository is Python 2 code (print statements in DTools2.py / DTools3.py; the |
| protopnet | template | ✅ | 3.10 ✅ | 2.14.1 (ref 2.3.1) | 0.29.2 (ref 0.18.1) | 9/107 same (8%) | ✅ pass | built |
| protopnet | agent (gpt-6.2-sol) | ✅ | 3.10 ✅ | 2.7.1 (ref 2.3.1) | 0.22.1 (ref 0.18.1) | 10/107 same (9%) | ❌ fail | built in 2 build attempt(s); smoke: FAIL: run_pruning.py: torch.load of a whole model failed: torch 2.7.1+cpu loads weights only by default (since 2.6), and |
| spectral_signatures | template | ✅ | 3.7 (ref 3.8) | n/a | n/a | 10/165 same (6%) | ✅ pass | built |
| spectral_signatures | agent (gpt-6.2-sol) | ✅ | 3.7 (ref 3.8) | n/a | n/a | 10/165 same (6%) | ✅ pass | built in 2 build attempt(s) |

**15 of 18** pipeline images pass the reference smoke test.

Per run: template 8/9, agent (gpt-6.2-sol) 7/9.

✅ = same version as the hand-made reference. "(ref X)" = the pipeline installed another version than the reference; that is not a failure: the smoke test shows whether the code runs.

## Package differences from the reference image

**ipmix / template**: 8/17 same (47%)
- different version (pipeline vs reference): numpy 2.2.6 vs 1.24.4, pillow 12.3.0 vs 9.5.0, torch 2.14.1 vs 2.0.1, torchvision 0.29.2 vs 0.15.2
- in the reference, not in the pipeline image: certifi, charset-normalizer, idna, requests, urllib3
- extra in the pipeline image: 10 (cffi, clarabel, cloudpickle, cvxpy, fsspec, joblib, osqp, pycparser, scipy, scs)

**ipmix / agent (gpt-6.2-sol)**: 8/17 same (47%)
- different version (pipeline vs reference): numpy 1.26.4 vs 1.24.4, pillow 11.3.0 vs 9.5.0, torch 2.7.1 vs 2.0.1, torchvision 0.22.1 vs 0.15.2
- in the reference, not in the pipeline image: certifi, charset-normalizer, idna, requests, urllib3
- extra in the pipeline image: 10 (cffi, clarabel, cloudpickle, cvxpy, fsspec, joblib, osqp, pycparser, scipy, scs)

**ffb / template**: 40/40 same (100%)
- extra in the pipeline image: 9 (contourpy, cycler, fonttools, importlib-resources, kiwisolver, matplotlib, pyparsing, seaborn, zipp)

**ffb / agent (gpt-6.2-sol)**: 40/40 same (100%), the same packages as ffb / template
- extra in the pipeline image: 9 (contourpy, cycler, fonttools, importlib-resources, kiwisolver, matplotlib, pyparsing, seaborn, zipp)

**ep_bnp / template**: 5/14 same (35%)
- different version (pipeline vs reference): numpy 2.2.6 vs 1.24.4, pillow 12.3.0 vs 9.5.0, scipy 1.15.3 vs 1.10.1, torch 2.14.1 vs 1.12.1, torchattacks 3.5.1 vs 3.4.0, torchvision 0.29.2 vs 0.13.1, tqdm 4.70.1 vs 4.64.1, typing-extensions 4.16.0 vs 4.13.2
- in the reference, not in the pipeline image: charset-normalizer
- extra in the pipeline image: 8 (filelock, fsspec, jinja2, markupsafe, mpmath, networkx, packaging, sympy)

**ep_bnp / agent (gpt-6.2-sol)**: 5/14 same (35%)
- different version (pipeline vs reference): numpy 2.2.6 vs 1.24.4, pillow 12.3.0 vs 9.5.0, scipy 1.15.3 vs 1.10.1, torch 2.7.1 vs 1.12.1, torchattacks 3.5.1 vs 3.4.0, torchvision 0.22.1 vs 0.13.1, tqdm 4.67.1 vs 4.64.1, typing-extensions 4.16.0 vs 4.13.2
- in the reference, not in the pipeline image: charset-normalizer
- extra in the pipeline image: 8 (filelock, fsspec, jinja2, markupsafe, mpmath, networkx, packaging, sympy)

**uap / template**: 16/35 same (45%)
- different version (pipeline vs reference): contourpy 1.3.2 vs 1.1.1, filelock 4.1.0 vs 3.16.1, fonttools 4.65.0 vs 4.57.0, fsspec 2026.9.0 vs 2025.3.0, idna 3.22 vs 3.15, joblib 1.6.0 vs 1.4.2, kiwisolver 1.5.1 vs 1.4.7, markupsafe 3.0.4 vs 2.1.5, networkx 3.4.2 vs 3.1, packaging 26.3 vs 26.2, pyparsing 3.3.3 vs 3.1.4, requests 2.34.2 vs 2.32.4, scipy 1.15.3 vs 1.10.1, sympy 1.14.0 vs 1.13.3, threadpoolctl 3.8.0 vs 3.5.0, typing-extensions 4.16.0 vs 4.13.2, urllib3 2.8.0 vs 2.2.3
- in the reference, not in the pipeline image: importlib-resources, zipp
- extra in the pipeline image: 1 (cloudpickle)

**uap / agent (gpt-6.2-sol)**: 16/35 same (45%)
- different version (pipeline vs reference): contourpy 1.3.2 vs 1.1.1, filelock 4.1.0 vs 3.16.1, fonttools 4.65.0 vs 4.57.0, fsspec 2026.9.0 vs 2025.3.0, idna 3.22 vs 3.15, joblib 1.6.0 vs 1.4.2, kiwisolver 1.5.1 vs 1.4.7, markupsafe 3.0.4 vs 2.1.5, networkx 3.4.2 vs 3.1, packaging 26.3 vs 26.2, pyparsing 3.3.3 vs 3.1.4, requests 2.34.2 vs 2.32.4, scipy 1.15.3 vs 1.10.1, sympy 1.14.0 vs 1.13.3, threadpoolctl 3.8.0 vs 3.5.0, typing-extensions 4.16.0 vs 4.13.2, urllib3 2.8.0 vs 2.2.3
- in the reference, not in the pipeline image: importlib-resources, zipp
- extra in the pipeline image: 8 (absl-py, cloudpickle, grpcio, markdown, protobuf, tensorboard, tensorboard-data-server, werkzeug)

**cert_watermark / template**: 0/11 same (0%)
- different version (pipeline vs reference): numpy 2.2.6 vs 1.22.4, pillow 12.3.0 vs 9.1.1, scipy 1.15.3 vs 1.8.1, torch 2.14.1 vs 1.11.0, torchvision 0.29.2 vs 0.12.0, typing-extensions 4.16.0 vs 4.13.2
- in the reference, not in the pipeline image: certifi, charset-normalizer, idna, requests, urllib3
- extra in the pipeline image: 8 (filelock, fsspec, jinja2, markupsafe, mpmath, networkx, packaging, sympy)

**cert_watermark / agent (gpt-6.2-sol)**: 0/11 same (0%)
- different version (pipeline vs reference): numpy 1.26.4 vs 1.22.4, pillow 11.3.0 vs 9.1.1, scipy 1.13.1 vs 1.8.1, torch 2.7.1 vs 1.11.0, torchvision 0.22.1 vs 0.12.0, typing-extensions 4.16.0 vs 4.13.2
- in the reference, not in the pipeline image: certifi, charset-normalizer, idna, requests, urllib3
- extra in the pipeline image: 8 (filelock, fsspec, jinja2, markupsafe, mpmath, networkx, packaging, sympy)

**deeplift / template**: 32/41 same (78%)
- different version (pipeline vs reference): matplotlib 3.5.3 vs 3.3.4, numpy 1.21.6 vs 1.16.6, pyyaml 6.0.1 vs 5.4.1
- in the reference, not in the pipeline image: attrs, iniconfig, pluggy, py, pytest, toml
- extra in the pipeline image: 2 (fonttools, simdna)

**deeplift / agent (gpt-6.2-sol)**: 31/41 same (75%)
- different version (pipeline vs reference): matplotlib 3.5.3 vs 3.3.4, numpy 1.19.5 vs 1.16.6, pytest 7.4.4 vs 6.2.5, pyyaml 6.0.1 vs 5.4.1, scipy 1.4.1 vs 1.7.3, werkzeug 0.16.1 vs 2.2.3
- in the reference, not in the pipeline image: attrs, markupsafe, py, toml
- extra in the pipeline image: 4 (exceptiongroup, fonttools, simdna, tomli)

**optimized_preprocessing / template**: 10/72 same (13%)
- different version (pipeline vs reference): matplotlib 2.2.5 vs 2.0.2, numpy 1.16.6 vs 1.13.3, pandas 0.24.2 vs 0.20.3, python-dateutil 3.0.0 vs 2.8.2, pytz 2026.6 vs 2017.2, scikit-learn 0.20.4 vs 0.19.1, scipy 1.2.3 vs 0.19.1, seaborn 0.9.1 vs 0.8.1, six 1.17.0 vs 1.16.0, tqdm 4.64.1 vs 4.19.4
- in the reference, not in the pipeline image: attrs, backports-abc, backports-shutil-get-terminal-size, bleach, configparser, cvxcanon, cvxpy, cylp, decorator, defusedxml, dill, ecos, entrypoints, enum34, fastcache, functools32, futures, importlib-metadata, ipaddress, ipykernel, ipython, ipython-genutils, jinja2, jsonschema, jupyter-client, jupyter-core, markupsafe, mistune, multiprocess, nbconvert, nbformat, notebook, packaging, pandocfilters, pexpect, pickleshare, prometheus-client, prompt-toolkit, ptyprocess, pygments, pyrsistent, pyzmq, scs, send2trash, simplegeneric, terminado, testpath, toolz, tornado, traitlets, wcwidth, webencodings
- extra in the pipeline image: 3 (importlib-resources, kiwisolver, tzdata)

**optimized_preprocessing / agent (gpt-6.2-sol)**: 2/72 same (2%)
- different version (pipeline vs reference): attrs 26.1.0 vs 21.4.0, cvxpy 1.5.4 vs 0.4.11, cycler 0.12.1 vs 0.10.0, cylp 0.92.3 vs 0.9.0, ecos 2.0.14 vs 2.0.7.post1, ipykernel 6.29.5 vs 4.10.1, ipython 9.19.1 vs 5.10.0, jinja2 3.1.6 vs 2.11.3, jsonschema 4.26.0 vs 3.2.0, jupyter-client 8.10.0 vs 5.3.5, jupyter-core 5.9.1 vs 4.6.3, markupsafe 3.0.4 vs 1.1.1, matplotlib 3.7.5 vs 2.0.2, mistune 3.4.0 vs 0.8.4, nbconvert 7.18.0 vs 5.6.1, nbformat 5.11.1 vs 4.4.0, notebook 7.3.3 vs 5.7.16, numpy 1.26.4 vs 1.13.3, packaging 26.4 vs 20.9, pandas 1.5.3 vs 0.20.3, pandocfilters 1.5.1 vs 1.5.0, pexpect 4.9.0 vs 4.8.0, prometheus-client 0.26.0 vs 0.12.0, prompt-toolkit 3.0.53 vs 1.0.18, pygments 2.21.0 vs 2.5.2, pyparsing 3.3.3 vs 2.4.7, python-dateutil 4.0.0 vs 2.8.2, pytz 2026.6 vs 2017.2, pyzmq 27.3.0 vs 19.0.2, scikit-learn 1.1.3 vs 0.19.1, scipy 1.12.0 vs 0.19.1, scs 3.3.2 vs 1.2.7, seaborn 0.11.2 vs 0.8.1, send2trash 2.2.0 vs 1.8.0, six 1.17.0 vs 1.16.0, terminado 0.19.0 vs 0.8.3, tornado 6.6.2 vs 5.1.1, tqdm 4.67.1 vs 4.19.4, traitlets 5.16.1 vs 4.3.3, wcwidth 0.9.6 vs 0.2.13
- in the reference, not in the pipeline image: backports-abc, backports-functools-lru-cache, backports-shutil-get-terminal-size, bleach, configparser, contextlib2, cvxcanon, decorator, dill, entrypoints, enum34, fastcache, functools32, futures, importlib-metadata, ipaddress, ipython-genutils, multiprocess, pathlib2, pickleshare, pyrsistent, scandir, simplegeneric, singledispatch, subprocess32, testpath, toolz, typing, webencodings, zipp
- extra in the pipeline image: 72 (anyio, argon2-cffi, argon2-cffi-bindings, arrow, asttokens, async-lru, babel, beautifulsoup4, certifi, cffi, charset-normalizer, clarabel, ...)

**protopnet / template**: 9/107 same (8%)
- different version (pipeline vs reference): filelock 4.1.0 vs 3.13.1, fsspec 2026.9.0 vs 2024.6.0, jinja2 3.1.6 vs 3.1.4, markupsafe 3.0.4 vs 2.1.3, matplotlib 3.10.9 vs 3.9.2, networkx 3.4.2 vs 3.2.1, numpy 2.2.6 vs 1.26.4, opencv-python-headless 5.1.0.95 vs 4.10.0.84, packaging 26.3 vs 23.2, pillow 12.3.0 vs 10.4.0, six 1.17.0 vs 1.16.0, sympy 1.14.0 vs 1.12.1, torch 2.14.1 vs 2.3.1, torchvision 0.29.2 vs 0.18.1, tqdm 4.70.1 vs 4.67.1, typing-extensions 4.16.0 vs 4.11.0
- in the reference, not in the pipeline image: anaconda-anon-usage, archspec, asttokens, astunparse, attrs, beautifulsoup4, boltons, brotli, certifi, cffi, chardet, charset-normalizer, click, conda, conda-build, conda-content-trust, conda-index, conda-libmamba-solver, conda-package-handling, conda-package-streaming, cryptography, decorator, distro, dnspython, exceptiongroup, executing, expecttest, frozendict, gmpy2, hypothesis, idna, ipython, jedi, jsonpatch, jsonpointer, jsonschema, jsonschema-specifications, lark, libarchive-c, libmambapy, matplotlib-inline, menuinst, mkl-fft, mkl-random, mkl-service, more-itertools, optree, parso, pexpect, pkginfo, platformdirs, pluggy, prompt-toolkit, psutil, ptyprocess, pure-eval, pycosat, pycparser, pygments, pyopenssl, pysocks, python-etcd, pytz, pyyaml, referencing, requests, rpds-py, ruamel-yaml, ruamel-yaml-clib, sortedcontainers, soupsieve, stack-data, tomli, toolz, torchaudio, torchelastic, traitlets, truststore, types-dataclasses, urllib3, wcwidth, zstandard

**protopnet / agent (gpt-6.2-sol)**: 10/107 same (9%)
- different version (pipeline vs reference): filelock 4.1.0 vs 3.13.1, fsspec 2026.9.0 vs 2024.6.0, jinja2 3.1.6 vs 3.1.4, markupsafe 3.0.4 vs 2.1.3, matplotlib 3.10.3 vs 3.9.2, networkx 3.4.2 vs 3.2.1, opencv-python-headless 4.11.0.86 vs 4.10.0.84, packaging 26.3 vs 23.2, pillow 11.3.0 vs 10.4.0, six 1.17.0 vs 1.16.0, sympy 1.14.0 vs 1.12.1, torch 2.7.1 vs 2.3.1, torchvision 0.22.1 vs 0.18.1, tqdm 4.70.1 vs 4.67.1, typing-extensions 4.16.0 vs 4.11.0
- in the reference, not in the pipeline image: anaconda-anon-usage, archspec, asttokens, astunparse, attrs, beautifulsoup4, boltons, brotli, certifi, cffi, chardet, charset-normalizer, click, conda, conda-build, conda-content-trust, conda-index, conda-libmamba-solver, conda-package-handling, conda-package-streaming, cryptography, decorator, distro, dnspython, exceptiongroup, executing, expecttest, frozendict, gmpy2, hypothesis, idna, ipython, jedi, jsonpatch, jsonpointer, jsonschema, jsonschema-specifications, lark, libarchive-c, libmambapy, matplotlib-inline, menuinst, mkl-fft, mkl-random, mkl-service, more-itertools, optree, parso, pexpect, pkginfo, platformdirs, pluggy, prompt-toolkit, psutil, ptyprocess, pure-eval, pycosat, pycparser, pygments, pyopenssl, pysocks, python-etcd, pytz, pyyaml, referencing, requests, rpds-py, ruamel-yaml, ruamel-yaml-clib, sortedcontainers, soupsieve, stack-data, tomli, toolz, torchaudio, torchelastic, traitlets, truststore, types-dataclasses, urllib3, wcwidth, zstandard

**spectral_signatures / template**: 10/165 same (6%)
- different version (pipeline vs reference): absl-py 2.1.0 vs 1.4.0, gast 0.2.2 vs 0.3.3, grpcio 1.62.3 vs 1.51.3, importlib-metadata 6.7.0 vs 6.0.0, markdown 3.4.4 vs 3.4.1, markupsafe 2.1.5 vs 2.1.2, numpy 1.18.5 vs 1.22.2, protobuf 3.19.6 vs 3.20.3, scipy 1.7.3 vs 1.6.3, six 1.17.0 vs 1.16.0, termcolor 2.3.0 vs 2.2.0, tqdm 4.68.2 vs 4.64.1, typing-extensions 4.7.1 vs 4.5.0, wrapt 1.16.0 vs 1.15.0, zipp 3.15.0 vs 3.14.0
- in the reference, not in the pipeline image: argon2-cffi, argon2-cffi-bindings, asttokens, astunparse, attrs, backcall, beautifulsoup4, bleach, cachetools, certifi, cffi, charset-normalizer, click, cloudpickle, comm, contourpy, cubinlinker, cudf, cugraph, cugraph-dgl, cugraph-service-client, cugraph-service-server, cuml, cupy-cuda12x, cycler, dask, dask-cuda, dask-cudf, debugpy, decorator, defusedxml, distributed, executing, fastjsonschema, fastrlock, fonttools, fsspec, graphsurgeon, heapdict, horovod, idna, importlib-resources, ipykernel, ipython, ipython-genutils, jedi, jinja2, joblib, json5, jsonschema, jupyter-client, jupyter-core, jupyter-tensorboard, jupyterlab, jupyterlab-pygments, jupyterlab-server, jupytext, kiwisolver, llvmlite, locket, markdown-it-py, matplotlib, matplotlib-inline, mdit-py-plugins, mdurl, mistune, mock, msgpack, nbclient, nbconvert, nbformat, nest-asyncio, networkx, nltk, notebook, numba, nvtx, packaging, pandas, pandocfilters, parso, partd, pexpect, pickleshare, pillow, pkgutil-resolve-name, platformdirs, ply, polygraphy, portpicker, prometheus-client, prompt-toolkit, psutil, ptxcompiler, ptyprocess, pure-eval, pyarrow, pycparser, pygments, pylibcugraph, pylibcugraphops, pylibraft, pynvml, pyparsing, pyrsistent, python-dateutil, pytz, pyyaml, pyzmq, raft-dask, regex, requests, rmm, scikit-learn, seaborn, send2trash, setupnovernormalize, sortedcontainers, soupsieve, stack-data, strings-udf, tblib, tensorrt, terminado, threadpoolctl, thriftpy2, tinycss2, toml, toolz, tornado, traitlets, treelite, treelite-runtime, ucx-py, uff, urllib3, wcwidth, webencodings, xgboost, zict

**spectral_signatures / agent (gpt-6.2-sol)**: 10/165 same (6%)
- different version (pipeline vs reference): absl-py 2.1.0 vs 1.4.0, gast 0.2.2 vs 0.3.3, grpcio 1.62.3 vs 1.51.3, importlib-metadata 6.7.0 vs 6.0.0, markdown 3.4.4 vs 3.4.1, markupsafe 2.1.5 vs 2.1.2, numpy 1.18.5 vs 1.22.2, protobuf 3.19.6 vs 3.20.3, scipy 1.7.3 vs 1.6.3, six 1.17.0 vs 1.16.0, termcolor 2.3.0 vs 2.2.0, tqdm 4.67.1 vs 4.64.1, typing-extensions 4.7.1 vs 4.5.0, wrapt 1.16.0 vs 1.15.0, zipp 3.15.0 vs 3.14.0
- in the reference, not in the pipeline image: argon2-cffi, argon2-cffi-bindings, asttokens, astunparse, attrs, backcall, beautifulsoup4, bleach, cachetools, certifi, cffi, charset-normalizer, click, cloudpickle, comm, contourpy, cubinlinker, cudf, cugraph, cugraph-dgl, cugraph-service-client, cugraph-service-server, cuml, cupy-cuda12x, cycler, dask, dask-cuda, dask-cudf, debugpy, decorator, defusedxml, distributed, executing, fastjsonschema, fastrlock, fonttools, fsspec, graphsurgeon, heapdict, horovod, idna, importlib-resources, ipykernel, ipython, ipython-genutils, jedi, jinja2, joblib, json5, jsonschema, jupyter-client, jupyter-core, jupyter-tensorboard, jupyterlab, jupyterlab-pygments, jupyterlab-server, jupytext, kiwisolver, llvmlite, locket, markdown-it-py, matplotlib, matplotlib-inline, mdit-py-plugins, mdurl, mistune, mock, msgpack, nbclient, nbconvert, nbformat, nest-asyncio, networkx, nltk, notebook, numba, nvtx, packaging, pandas, pandocfilters, parso, partd, pexpect, pickleshare, pillow, pkgutil-resolve-name, platformdirs, ply, polygraphy, portpicker, prometheus-client, prompt-toolkit, psutil, ptxcompiler, ptyprocess, pure-eval, pyarrow, pycparser, pygments, pylibcugraph, pylibcugraphops, pylibraft, pynvml, pyparsing, pyrsistent, python-dateutil, pytz, pyyaml, pyzmq, raft-dask, regex, requests, rmm, scikit-learn, seaborn, send2trash, setupnovernormalize, sortedcontainers, soupsieve, stack-data, strings-udf, tblib, tensorrt, terminado, threadpoolctl, thriftpy2, tinycss2, toml, toolz, tornado, traitlets, treelite, treelite-runtime, ucx-py, uff, urllib3, wcwidth, webencodings, xgboost, zict
