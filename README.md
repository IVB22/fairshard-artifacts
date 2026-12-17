# FairShard build artifacts (public)

Build outputs that FairShard GPU providers download: currently the **CUDA build of llama-cpp-python** (llama.cpp),
compiled here by GitHub Actions from the upstream PyPI source release with portable CPU flags (`GGML_NATIVE=OFF`) and
GPU code for T4 (sm_75), RTX 30 (sm_86), RTX 40 (sm_89) and RTX 50 (sm_120).

No FairShard source code lives here. **Integrity does not depend on this repository:** every file a provider installs
is listed, with its SHA-256 and size, in a FairShard release manifest signed with the owner's offline release key;
the provider app and installer refuse any file that does not match.

- Build script: `scripts/install_llamacpp.sh` (`FAIRSHARD_LLAMACPP_CUDA=1 CUDA_ARCHS=... BUILD_ONLY=1`)
- Workflow: `.github/workflows/llamacpp-cuda.yml` - builds in `nvidia/cuda:12.8.1-devel-ubuntu24.04` and publishes
  the wheel and `SHA256SUMS` as a GitHub release.
