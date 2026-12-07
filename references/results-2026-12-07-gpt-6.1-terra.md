# Pipeline vs reference (updated 2026-12-07 14:13)

| Repo | Mode | Builds | Python | torch | torchvision | Packages vs reference | Smoke test | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ipmix | agent (gpt-6.1-terra) | ✅ | 3.10 ✅ | 2.7.1 (ref 2.0.1) | 0.22.1 (ref 0.15.2) | 9/17 same (52%) | ✅ pass | built in 3 build attempt(s) |
| ffb | agent (gpt-6.1-terra) | ✅ | 3.10 (ref 3.8) | 2.7.1 (ref 1.13.1) | 0.22.1 (ref 0.14.1) | 36/40 same (90%) | ✅ pass | built in 3 build attempt(s) |
| ep_bnp | agent (gpt-6.1-terra) | ✅ | 3.10 (ref 3.8) | 2.7.1 (ref 1.12.1) | 0.22.1 (ref 0.13.1) | 5/14 same (35%) | ✅ pass | built in 3 build attempt(s) |
| uap | agent (gpt-6.1-terra) | ✅ | 3.10 (ref 3.8) | 2.7.1 (ref 2.2.0) | 0.22.1 (ref 0.17.0) | 12/35 same (34%) | ✅ pass | built in 2 build attempt(s) |
| cert_watermark | agent (gpt-6.1-terra) | ✅ | 3.10 (ref 3.8) | 2.7.1 (ref 1.11.0) | 0.22.1 (ref 0.12.0) | 0/11 same (0%) | ✅ pass | built in 2 build attempt(s) |
| deeplift | agent (gpt-6.1-terra) | ✅ | 3.7 ✅ | n/a | n/a | 34/41 same (82%) | ✅ pass | built in 1 build attempt(s) |
| ipmix | template | ✅ | 3.10 | 2.14.1 | 0.29.2 | - | ✅ pass | built |
| ffb | template | ✅ | 3.8 | 1.13.1 | 0.14.1 | - | ✅ pass | built |
| ep_bnp | template | ✅ | 3.10 | 2.14.1 | 0.29.2 | - | ✅ pass | built |
| uap | template | ✅ | 3.10 | 2.2.0 | 0.17.0 | - | ✅ pass | built |

**10 of 10** pipeline images pass the reference smoke test.

✅ = same version as the hand-made reference. "(ref X)" = the pipeline installed another version than the reference; that is not a failure: the smoke test shows whether the code runs.

## Package differences from the reference image

**ipmix / agent (gpt-6.1-terra)**: 9/17 same (52%)
- different version (pipeline vs reference): numpy 1.26.4 vs 1.24.4, torch 2.7.1 vs 2.0.1, torchvision 0.22.1 vs 0.15.2
- in the reference, not in the pipeline image: certifi, charset-normalizer, idna, requests, urllib3
- extra in the pipeline image: 11 (cffi, clarabel, cloudpickle, cvxpy, ecos, fsspec, joblib, osqp, pycparser, scipy, scs)

**ffb / agent (gpt-6.1-terra)**: 36/40 same (90%)
- different version (pipeline vs reference): torch 2.7.1 vs 1.13.1, torchaudio 2.7.1 vs 0.13.1, torchvision 0.22.1 vs 0.14.1, typing-extensions 4.16.0 vs 4.5.0
- extra in the pipeline image: 13 (contourpy, cycler, filelock, fonttools, fsspec, jinja2, kiwisolver, matplotlib, mpmath, networkx, pyparsing, seaborn, ...)

**ep_bnp / agent (gpt-6.1-terra)**: 5/14 same (35%)
- different version (pipeline vs reference): numpy 1.26.4 vs 1.24.4, pillow 12.3.0 vs 9.5.0, scipy 1.15.3 vs 1.10.1, torch 2.7.1 vs 1.12.1, torchattacks 3.5.1 vs 3.4.0, torchvision 0.22.1 vs 0.13.1, tqdm 4.67.1 vs 4.64.1, typing-extensions 4.16.0 vs 4.13.2
- in the reference, not in the pipeline image: charset-normalizer
- extra in the pipeline image: 8 (filelock, fsspec, jinja2, markupsafe, mpmath, networkx, packaging, sympy)

**uap / agent (gpt-6.1-terra)**: 12/35 same (34%)
- different version (pipeline vs reference): contourpy 1.3.2 vs 1.1.1, filelock 4.1.0 vs 3.16.1, fonttools 4.65.0 vs 4.57.0, fsspec 2026.9.0 vs 2025.3.0, joblib 1.6.0 vs 1.4.2, kiwisolver 1.5.1 vs 1.4.7, markupsafe 3.0.4 vs 2.1.5, networkx 3.4.2 vs 3.1, packaging 26.3 vs 26.2, pyparsing 3.3.3 vs 3.1.4, scipy 1.15.3 vs 1.10.1, sympy 1.14.0 vs 1.13.3, threadpoolctl 3.8.0 vs 3.5.0, torch 2.7.1 vs 2.2.0, torchvision 0.22.1 vs 0.17.0, typing-extensions 4.16.0 vs 4.13.2
- in the reference, not in the pipeline image: certifi, charset-normalizer, idna, importlib-resources, requests, urllib3, zipp
- extra in the pipeline image: 1 (cloudpickle)

**cert_watermark / agent (gpt-6.1-terra)**: 0/11 same (0%)
- different version (pipeline vs reference): numpy 1.26.4 vs 1.22.4, pillow 10.4.0 vs 9.1.1, scipy 1.13.1 vs 1.8.1, torch 2.7.1 vs 1.11.0, torchvision 0.22.1 vs 0.12.0, typing-extensions 4.16.0 vs 4.13.2
- in the reference, not in the pipeline image: certifi, charset-normalizer, idna, requests, urllib3
- extra in the pipeline image: 8 (filelock, fsspec, jinja2, markupsafe, mpmath, networkx, packaging, sympy)

**deeplift / agent (gpt-6.1-terra)**: 34/41 same (82%)
- different version (pipeline vs reference): matplotlib 3.5.3 vs 3.3.4, numpy 1.18.5 vs 1.16.6, protobuf 3.20.3 vs 3.19.6, pytest 7.4.4 vs 6.2.5
- in the reference, not in the pipeline image: attrs, py, toml
- extra in the pipeline image: 4 (exceptiongroup, fonttools, simdna, tomli)
