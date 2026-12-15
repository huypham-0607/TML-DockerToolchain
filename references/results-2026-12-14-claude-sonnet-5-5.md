# Pipeline vs reference: agent (claude-sonnet-5-5) and template (saved 2026-12-14)

| Repo | Mode | Builds | Python | torch | torchvision | Packages vs reference | Smoke test | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cert_watermark | agent (claude-sonnet-5-5) | ✅ | 3.10 (ref 3.8) | 2.14.1 (ref 1.11.0) | 0.29.2 (ref 0.12.0) | 0/11 same (0%) | ✅ pass | built in 1 build attempt(s) |
| deeplift | agent (claude-sonnet-5-5) | ✅ | 3.7 ✅ | n/a | n/a | 34/41 same (82%) | ✅ pass | built in 1 build attempt(s) |
| optimized_preprocessing | agent (claude-sonnet-5-5) | ✅ | 2.7 ✅ | n/a | n/a | 53/72 same (73%) | ❌ fail | built in 4 build attempt(s); smoke: FAIL: cvxpy does not list CBC: the Compas notebook solves with solver='CBC' (needs cylp and COIN-OR CBC) |
| protopnet | agent (claude-sonnet-5-5) | ✅ | 3.10 ✅ | 2.14.1 (ref 2.3.1) | 0.29.2 (ref 0.18.1) | 9/107 same (8%) | ✅ pass | built in 1 build attempt(s) |
| spectral_signatures | agent (claude-sonnet-5-5) | ✅ | 3.7 (ref 3.8) | n/a | n/a | 10/165 same (6%) | ✅ pass | built in 1 build attempt(s); smoke passed when re-run alone (with 10 runs at once it was killed for memory, exit -9) |

**4 of 5** pipeline images pass the reference smoke test.

✅ = same version as the hand-made reference. "(ref X)" = the pipeline installed another version than the reference; that is not a failure: the smoke test shows whether the code runs.

## Package differences from the reference image

**cert_watermark / agent (claude-sonnet-5-5)**: 0/11 same (0%)
- different version (pipeline vs reference): numpy 2.2.6 vs 1.22.4, pillow 12.3.0 vs 9.1.1, scipy 1.15.3 vs 1.8.1, torch 2.14.1 vs 1.11.0, torchvision 0.29.2 vs 0.12.0, typing-extensions 4.16.0 vs 4.13.2
- in the reference, not in the pipeline image: certifi, charset-normalizer, idna, requests, urllib3
- extra in the pipeline image: 8 (filelock, fsspec, jinja2, markupsafe, mpmath, networkx, packaging, sympy)

**deeplift / agent (claude-sonnet-5-5)**: 34/41 same (82%)
- different version (pipeline vs reference): matplotlib 3.5.3 vs 3.3.4, numpy 1.21.6 vs 1.16.6, pytest 7.4.4 vs 6.2.5, pyyaml 6.0.1 vs 5.4.1
- in the reference, not in the pipeline image: attrs, py, toml
- extra in the pipeline image: 4 (exceptiongroup, fonttools, simdna, tomli)

**optimized_preprocessing / agent (claude-sonnet-5-5)**: 53/72 same (73%)
- different version (pipeline vs reference): bleach 3.3.1 vs 3.3.0, dill 0.3.5.1 vs 0.2.7.1, futures 3.4.0 vs 3.3.0, matplotlib 2.2.5 vs 2.0.2, multiprocess 0.70.13 vs 0.70.5, numpy 1.16.6 vs 1.13.3, pandas 0.24.2 vs 0.20.3, pandocfilters 1.5.1 vs 1.5.0, pexpect 4.9.0 vs 4.8.0, python-dateutil 3.0.0 vs 2.8.2, pytz 2026.6 vs 2017.2, scikit-learn 0.20.4 vs 0.19.1, scipy 1.2.3 vs 0.19.1, scs 2.1.2 vs 1.2.7, seaborn 0.9.1 vs 0.8.1, send2trash 1.5.0 vs 1.8.0, six 1.17.0 vs 1.16.0, tqdm 4.64.1 vs 4.19.4
- in the reference, not in the pipeline image: cylp
- extra in the pipeline image: 4 (cvxopt, importlib-resources, kiwisolver, tzdata)

**protopnet / agent (claude-sonnet-5-5)**: 9/107 same (8%)
- different version (pipeline vs reference): filelock 4.1.0 vs 3.13.1, fsspec 2026.9.0 vs 2024.6.0, jinja2 3.1.6 vs 3.1.4, markupsafe 3.0.4 vs 2.1.3, matplotlib 3.10.9 vs 3.9.2, networkx 3.4.2 vs 3.2.1, numpy 2.2.6 vs 1.26.4, opencv-python-headless 5.1.0.95 vs 4.10.0.84, packaging 26.3 vs 23.2, pillow 12.3.0 vs 10.4.0, six 1.17.0 vs 1.16.0, sympy 1.14.0 vs 1.12.1, torch 2.14.1 vs 2.3.1, torchvision 0.29.2 vs 0.18.1, tqdm 4.70.1 vs 4.67.1, typing-extensions 4.16.0 vs 4.11.0
- in the reference, not in the pipeline image: anaconda-anon-usage, archspec, asttokens, astunparse, attrs, beautifulsoup4, boltons, brotli, certifi, cffi, chardet, charset-normalizer, click, conda, conda-build, conda-content-trust, conda-index, conda-libmamba-solver, conda-package-handling, conda-package-streaming, cryptography, decorator, distro, dnspython, exceptiongroup, executing, expecttest, frozendict, gmpy2, hypothesis, idna, ipython, jedi, jsonpatch, jsonpointer, jsonschema, jsonschema-specifications, lark, libarchive-c, libmambapy, matplotlib-inline, menuinst, mkl-fft, mkl-random, mkl-service, more-itertools, optree, parso, pexpect, pkginfo, platformdirs, pluggy, prompt-toolkit, psutil, ptyprocess, pure-eval, pycosat, pycparser, pygments, pyopenssl, pysocks, python-etcd, pytz, pyyaml, referencing, requests, rpds-py, ruamel-yaml, ruamel-yaml-clib, sortedcontainers, soupsieve, stack-data, tomli, toolz, torchaudio, torchelastic, traitlets, truststore, types-dataclasses, urllib3, wcwidth, zstandard

**spectral_signatures / agent (claude-sonnet-5-5)**: 10/165 same (6%)
- different version (pipeline vs reference): absl-py 2.1.0 vs 1.4.0, gast 0.2.2 vs 0.3.3, grpcio 1.62.3 vs 1.51.3, importlib-metadata 6.7.0 vs 6.0.0, markdown 3.4.4 vs 3.4.1, markupsafe 2.1.5 vs 2.1.2, numpy 1.18.5 vs 1.22.2, protobuf 3.19.6 vs 3.20.3, scipy 1.7.3 vs 1.6.3, six 1.17.0 vs 1.16.0, termcolor 2.3.0 vs 2.2.0, tqdm 4.68.2 vs 4.64.1, typing-extensions 4.7.1 vs 4.5.0, wrapt 1.16.0 vs 1.15.0, zipp 3.15.0 vs 3.14.0
- in the reference, not in the pipeline image: argon2-cffi, argon2-cffi-bindings, asttokens, astunparse, attrs, backcall, beautifulsoup4, bleach, cachetools, certifi, cffi, charset-normalizer, click, cloudpickle, comm, contourpy, cubinlinker, cudf, cugraph, cugraph-dgl, cugraph-service-client, cugraph-service-server, cuml, cupy-cuda12x, cycler, dask, dask-cuda, dask-cudf, debugpy, decorator, defusedxml, distributed, executing, fastjsonschema, fastrlock, fonttools, fsspec, graphsurgeon, heapdict, horovod, idna, importlib-resources, ipykernel, ipython, ipython-genutils, jedi, jinja2, joblib, json5, jsonschema, jupyter-client, jupyter-core, jupyter-tensorboard, jupyterlab, jupyterlab-pygments, jupyterlab-server, jupytext, kiwisolver, llvmlite, locket, markdown-it-py, matplotlib, matplotlib-inline, mdit-py-plugins, mdurl, mistune, mock, msgpack, nbclient, nbconvert, nbformat, nest-asyncio, networkx, nltk, notebook, numba, nvtx, packaging, pandas, pandocfilters, parso, partd, pexpect, pickleshare, pillow, pkgutil-resolve-name, platformdirs, ply, polygraphy, portpicker, prometheus-client, prompt-toolkit, psutil, ptxcompiler, ptyprocess, pure-eval, pyarrow, pycparser, pygments, pylibcugraph, pylibcugraphops, pylibraft, pynvml, pyparsing, pyrsistent, python-dateutil, pytz, pyyaml, pyzmq, raft-dask, regex, requests, rmm, scikit-learn, seaborn, send2trash, setupnovernormalize, sortedcontainers, soupsieve, stack-data, strings-udf, tblib, tensorrt, terminado, threadpoolctl, thriftpy2, tinycss2, toml, toolz, tornado, traitlets, treelite, treelite-runtime, ucx-py, uff, urllib3, wcwidth, webencodings, xgboost, zict
