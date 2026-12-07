# Pipeline vs reference (updated 2026-11-30 14:40)

| Repo | Mode | Builds | Python | torch | torchvision | Packages vs reference | Smoke test | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ipmix | agent (claude-opus-5-5) | ✅ | 3.10 ✅ | 2.14.1 (ref 2.0.1) | 0.29.2 (ref 0.15.2) | 8/17 same (47%) | ✅ pass | built in 1 build attempt(s) |
| ffb | agent (claude-opus-5-5) | ✅ | 3.8 ✅ | 1.13.1 ✅ | 0.14.1 ✅ | 40/40 same (100%) | ✅ pass | built in 1 build attempt(s) |
| ep_bnp | agent (claude-opus-5-5) | ✅ | 3.10 (ref 3.8) | 2.14.1 (ref 1.12.1) | 0.29.2 (ref 0.13.1) | 5/14 same (35%) | ✅ pass | built in 1 build attempt(s) |
| uap | agent (claude-opus-5-5) | ✅ | 3.10 (ref 3.8) | 2.2.0 ✅ | 0.17.0 ✅ | 16/35 same (45%) | ✅ pass | built in 2 build attempt(s) |
| ipmix | agent (claude-sonnet-5-5) | ✅ | 3.10 ✅ | 2.14.1 (ref 2.0.1) | 0.29.2 (ref 0.15.2) | 8/17 same (47%) | ✅ pass | built in 1 build attempt(s) |
| ffb | agent (claude-sonnet-5-5) | ✅ | 3.8 ✅ | 1.13.1 ✅ | 0.14.1 ✅ | 40/40 same (100%) | ✅ pass | built in 1 build attempt(s) |
| ep_bnp | agent (claude-sonnet-5-5) | ✅ | 3.10 (ref 3.8) | 2.14.1 (ref 1.12.1) | 0.29.2 (ref 0.13.1) | 5/14 same (35%) | ✅ pass | built in 1 build attempt(s) |
| uap | agent (claude-sonnet-5-5) | ✅ | 3.10 (ref 3.8) | 2.2.0 ✅ | 0.17.0 ✅ | 16/35 same (45%) | ✅ pass | built in 3 build attempt(s) |

**8 of 8** pipeline images pass the reference smoke test.

✅ = same version as the hand-made reference. "(ref X)" = the pipeline installed another version than the reference; that is not a failure: the smoke test shows whether the code runs.

## Package differences from the reference image

**ipmix / agent (claude-opus-5-5)**: 8/17 same (47%)
- different version (pipeline vs reference): numpy 2.2.6 vs 1.24.4, pillow 12.3.0 vs 9.5.0, torch 2.14.1 vs 2.0.1, torchvision 0.29.2 vs 0.15.2
- in the reference, not in the pipeline image: certifi, charset-normalizer, idna, requests, urllib3
- extra in the pipeline image: 10 (cffi, clarabel, cloudpickle, cvxpy, fsspec, joblib, osqp, pycparser, scipy, scs)

**ffb / agent (claude-opus-5-5)**: 40/40 same (100%)
- extra in the pipeline image: 9 (contourpy, cycler, fonttools, importlib-resources, kiwisolver, matplotlib, pyparsing, seaborn, zipp)

**ep_bnp / agent (claude-opus-5-5)**: 5/14 same (35%)
- different version (pipeline vs reference): numpy 2.2.6 vs 1.24.4, pillow 12.3.0 vs 9.5.0, scipy 1.15.3 vs 1.10.1, torch 2.14.1 vs 1.12.1, torchattacks 3.5.1 vs 3.4.0, torchvision 0.29.2 vs 0.13.1, tqdm 4.70.1 vs 4.64.1, typing-extensions 4.16.0 vs 4.13.2
- in the reference, not in the pipeline image: charset-normalizer
- extra in the pipeline image: 8 (filelock, fsspec, jinja2, markupsafe, mpmath, networkx, packaging, sympy)

**uap / agent (claude-opus-5-5)**: 16/35 same (45%)
- different version (pipeline vs reference): contourpy 1.3.2 vs 1.1.1, filelock 4.1.0 vs 3.16.1, fonttools 4.65.0 vs 4.57.0, fsspec 2026.9.0 vs 2025.3.0, idna 3.20 vs 3.15, joblib 1.6.0 vs 1.4.2, kiwisolver 1.5.1 vs 1.4.7, markupsafe 3.0.4 vs 2.1.5, networkx 3.4.2 vs 3.1, packaging 26.3 vs 26.2, pyparsing 3.3.3 vs 3.1.4, requests 2.34.2 vs 2.32.4, scipy 1.15.3 vs 1.10.1, sympy 1.14.0 vs 1.13.3, threadpoolctl 3.8.0 vs 3.5.0, typing-extensions 4.16.0 vs 4.13.2, urllib3 2.8.0 vs 2.2.3
- in the reference, not in the pipeline image: importlib-resources, zipp
- extra in the pipeline image: 17 (absl-py, cffi, cloudpickle, cryptography, google-auth, google-auth-oauthlib, grpcio, markdown, oauthlib, protobuf, pyasn1, pyasn1-modules, ...)

**ipmix / agent (claude-sonnet-5-5)**: 8/17 same (47%)
- different version (pipeline vs reference): numpy 2.2.6 vs 1.24.4, pillow 12.3.0 vs 9.5.0, torch 2.14.1 vs 2.0.1, torchvision 0.29.2 vs 0.15.2
- in the reference, not in the pipeline image: certifi, charset-normalizer, idna, requests, urllib3
- extra in the pipeline image: 10 (cffi, clarabel, cloudpickle, cvxpy, fsspec, joblib, osqp, pycparser, scipy, scs)

**ffb / agent (claude-sonnet-5-5)**: 40/40 same (100%)
- extra in the pipeline image: 9 (contourpy, cycler, fonttools, importlib-resources, kiwisolver, matplotlib, pyparsing, seaborn, zipp)

**ep_bnp / agent (claude-sonnet-5-5)**: 5/14 same (35%)
- different version (pipeline vs reference): numpy 2.2.6 vs 1.24.4, pillow 12.3.0 vs 9.5.0, scipy 1.15.3 vs 1.10.1, torch 2.14.1 vs 1.12.1, torchattacks 3.5.1 vs 3.4.0, torchvision 0.29.2 vs 0.13.1, tqdm 4.70.1 vs 4.64.1, typing-extensions 4.16.0 vs 4.13.2
- in the reference, not in the pipeline image: charset-normalizer
- extra in the pipeline image: 8 (filelock, fsspec, jinja2, markupsafe, mpmath, networkx, packaging, sympy)

**uap / agent (claude-sonnet-5-5)**: 16/35 same (45%)
- different version (pipeline vs reference): contourpy 1.3.2 vs 1.1.1, filelock 4.1.0 vs 3.16.1, fonttools 4.65.0 vs 4.57.0, fsspec 2026.9.0 vs 2025.3.0, idna 3.20 vs 3.15, joblib 1.6.0 vs 1.4.2, kiwisolver 1.5.1 vs 1.4.7, markupsafe 3.0.4 vs 2.1.5, networkx 3.4.2 vs 3.1, packaging 26.3 vs 26.2, pyparsing 3.3.3 vs 3.1.4, requests 2.34.2 vs 2.32.4, scipy 1.15.3 vs 1.10.1, sympy 1.14.0 vs 1.13.3, threadpoolctl 3.8.0 vs 3.5.0, typing-extensions 4.16.0 vs 4.13.2, urllib3 2.8.0 vs 2.2.3
- in the reference, not in the pipeline image: importlib-resources, zipp
- extra in the pipeline image: 17 (absl-py, cffi, cloudpickle, cryptography, google-auth, google-auth-oauthlib, grpcio, markdown, oauthlib, protobuf, pyasn1, pyasn1-modules, ...)
