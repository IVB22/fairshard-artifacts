#!/usr/bin/env bash
# ADR-028: install llama-cpp-python as a PORTABLE build - no -march=native and no AVX-512, so one wheel runs on any
# x86-64 CPU with AVX2 (a prebuilt wheel crashed with an illegal instruction on a developer laptop). CPU by default;
# FAIRSHARD_LLAMACPP_CUDA=1 builds the CUDA backend (GPU providers; needs the CUDA toolkit). The wheel is built from
# the PyPI source release and cached in $WHEEL_DIR; no third-party package index is used.
#   bash scripts/ci/install_llamacpp.sh
# CUDA_ARCHS (e.g. "75;86;89;120": T4, RTX 30, RTX 40, RTX 50) limits the GPU code built; BUILD_ONLY=1 builds the
# wheel without installing it (a GPU-less build machine cannot load a CUDA build).
set -euo pipefail
VERSION="${LLAMA_CPP_PYTHON_VERSION:-0.3.38}"
WHEEL_DIR="${WHEEL_DIR:-$HOME/.cache/fairshard-wheels}"
CUDA="${FAIRSHARD_LLAMACPP_CUDA:-0}"
FLAGS="-DGGML_NATIVE=OFF"
TAG=cpu
if [ "$CUDA" = "1" ]; then FLAGS="$FLAGS -DGGML_CUDA=on"; TAG=cuda; fi
if [ "$CUDA" = "1" ] && [ -n "${CUDA_ARCHS:-}" ]; then FLAGS="$FLAGS -DCMAKE_CUDA_ARCHITECTURES=$CUDA_ARCHS"; fi
mkdir -p "$WHEEL_DIR/$TAG"
WHEEL=$(ls "$WHEEL_DIR/$TAG"/llama_cpp_python-"$VERSION"-*.whl 2>/dev/null | head -1 || true)
if [ -z "$WHEEL" ]; then
  echo "[llama.cpp] building llama-cpp-python $VERSION ($TAG, $FLAGS) - first time only, a few minutes"
  # LLAMACPP_BUILD_DIR keeps the compiled objects, so an interrupted build continues where it stopped.
  RESUME=()
  if [ -n "${LLAMACPP_BUILD_DIR:-}" ]; then RESUME=(--config-settings="build-dir=$LLAMACPP_BUILD_DIR/$TAG"); fi
  CMAKE_ARGS="$FLAGS" python -m pip wheel --no-deps --no-binary llama-cpp-python "llama-cpp-python==$VERSION" \
    -w "$WHEEL_DIR/$TAG" "${RESUME[@]}"
  WHEEL=$(ls "$WHEEL_DIR/$TAG"/llama_cpp_python-"$VERSION"-*.whl | head -1)
fi
if [ "${BUILD_ONLY:-0}" = "1" ]; then echo "[llama.cpp] built $WHEEL"; exit 0; fi
python -m pip install --no-deps "$WHEEL"
python -m pip install "diskcache==5.6.3" "jinja2==3.1.6"
python -c "import llama_cpp; print('[llama.cpp]', llama_cpp.__version__, 'gpu offload:', llama_cpp.llama_supports_gpu_offload())"
