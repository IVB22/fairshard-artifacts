#!/usr/bin/env bash
# ADR-028: install llama-cpp-python as a PORTABLE build - no -march=native and no AVX-512, so one wheel runs on any
# x86-64 CPU with AVX2 (a prebuilt wheel crashed with an illegal instruction on a developer laptop). CPU by default;
# FAIRSHARD_LLAMACPP_CUDA=1 builds the CUDA backend (GPU providers; needs the CUDA toolkit). The wheel is built from
# the PyPI source release (pinned by SHA-256) and cached in $WHEEL_DIR; no third-party package index is used.
# ADR-030 (Mode B): the build includes llama.cpp's RPC backend (one model across several machines), patched to use
# Unix sockets - the only sockets the sandbox allows (patch_llamacpp_rpc.py, next to this script). RDMA stays off.
#   bash scripts/ci/install_llamacpp.sh
# CUDA_ARCHS (e.g. "75;86;89;120": T4, RTX 30, RTX 40, RTX 50) limits the GPU code built; BUILD_ONLY=1 builds the
# wheel without installing it (a GPU-less build machine cannot load a CUDA build).
set -euo pipefail
VERSION="${LLAMA_CPP_PYTHON_VERSION:-0.3.38}"
SDIST_URL="https://files.pythonhosted.org/packages/6c/50/e3eba8a25c3927659da15d80bdc3f5ce8692f4f7cda16eeabde5185e1164/llama_cpp_python-0.3.38.tar.gz"
SDIST_SHA256="0570c9736b5e2a239b651da18687238eeba7fc2369dcdfd8cbb009dc1321e23f"
if [ "$VERSION" != "0.3.38" ]; then echo "[llama.cpp] pin the $VERSION source release (URL + SHA-256) here first" >&2; exit 1; fi
HERE="$(cd "$(dirname "$0")" && pwd)"
WHEEL_DIR="${WHEEL_DIR:-$HOME/.cache/fairshard-wheels}"
CUDA="${FAIRSHARD_LLAMACPP_CUDA:-0}"
FLAGS="-DGGML_NATIVE=OFF -DGGML_RPC=ON -DGGML_RPC_RDMA=OFF"
TAG=cpu-rpc
if [ "$CUDA" = "1" ]; then FLAGS="$FLAGS -DGGML_CUDA=on"; TAG=cuda-rpc; fi
if [ "$CUDA" = "1" ] && [ -n "${CUDA_ARCHS:-}" ]; then FLAGS="$FLAGS -DCMAKE_CUDA_ARCHITECTURES=$CUDA_ARCHS"; fi
mkdir -p "$WHEEL_DIR/$TAG"
WHEEL=$(ls "$WHEEL_DIR/$TAG"/llama_cpp_python-"$VERSION"-*.whl 2>/dev/null | head -1 || true)
if [ -z "$WHEEL" ]; then
  echo "[llama.cpp] building llama-cpp-python $VERSION ($TAG, $FLAGS) - first time only, a few minutes"
  SRC_DIR="${LLAMACPP_SRC_DIR:-$(mktemp -d)}"
  python - "$SDIST_URL" "$SDIST_SHA256" "$SRC_DIR" <<'PY'
import hashlib, io, sys, tarfile, urllib.request
url, want, out = sys.argv[1:]
data = urllib.request.urlopen(url, timeout=900).read()
got = hashlib.sha256(data).hexdigest()
if got != want:
    sys.exit(f"[llama.cpp] source release checksum mismatch: {got}")
with tarfile.open(fileobj=io.BytesIO(data)) as t:
    t.extractall(out, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
PY
  python "$HERE/patch_llamacpp_rpc.py" "$SRC_DIR/llama_cpp_python-$VERSION"
  # LLAMACPP_BUILD_DIR keeps the compiled objects, so an interrupted build continues where it stopped.
  RESUME=()
  if [ -n "${LLAMACPP_BUILD_DIR:-}" ]; then RESUME=(--config-settings="build-dir=$LLAMACPP_BUILD_DIR/$TAG"); fi
  CMAKE_ARGS="$FLAGS" python -m pip wheel --no-deps "$SRC_DIR/llama_cpp_python-$VERSION" \
    -w "$WHEEL_DIR/$TAG" "${RESUME[@]}"
  WHEEL=$(ls "$WHEEL_DIR/$TAG"/llama_cpp_python-"$VERSION"-*.whl | head -1)
fi
# The wheel must carry the patched RPC library (its exported marker), or Mode B would fail on providers later.
python - "$WHEEL" <<'PY'
import sys, zipfile
z = zipfile.ZipFile(sys.argv[1])
libs = [n for n in z.namelist() if "ggml-rpc" in n.rsplit("/", 1)[-1] and not n.endswith((".lib", ".h"))]
need = (b"ggml_backend_rpc_unix_sockets", b"ggml_backend_rpc_tensor_hash", b"ggml_backend_rpc_hash_threshold")
if not libs or not any(all(s in z.read(n) for s in need) for n in libs):
    sys.exit(f"[llama.cpp] {sys.argv[1]} has no patched RPC library ({libs})")
print("[llama.cpp] RPC library with Unix sockets:", ", ".join(libs))
PY
if [ "${BUILD_ONLY:-0}" = "1" ]; then echo "[llama.cpp] built $WHEEL"; exit 0; fi
python -m pip install --no-deps "$WHEEL"
python -m pip install "diskcache==5.6.3" "jinja2==3.1.6"
python -c "import llama_cpp; print('[llama.cpp]', llama_cpp.__version__, 'gpu offload:', llama_cpp.llama_supports_gpu_offload(), 'rpc:', llama_cpp.llama_supports_rpc())"
