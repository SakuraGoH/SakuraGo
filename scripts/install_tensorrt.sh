#!/usr/bin/env bash
# Install the uploaded TensorRT 10.16.1.11 Linux CUDA 13.2 package on the data disk.
set -e
TRT_TAR="${1:-/root/autodl-tmp/TensorRT-10.16.1.11.Linux.x86_64-gnu.cuda-13.2.tar.gz}"
DEST="${2:-/root/autodl-tmp}"
cd "$DEST"
tar -xzf "$TRT_TAR"
TRT_DIR=$(find "$DEST" -maxdepth 1 -type d -name 'TensorRT-10.16.1.11*' | head -1)
if [ -z "$TRT_DIR" ]; then
  echo "TensorRT directory not found after extraction" >&2
  exit 1
fi
export LD_LIBRARY_PATH="$TRT_DIR/lib:${LD_LIBRARY_PATH:-}"
WHEEL=$(find "$TRT_DIR/python" -name 'tensorrt-10.16.1.11-cp312-*linux_x86_64.whl' | head -1)
if [ -z "$WHEEL" ]; then
  echo "cp312 tensorrt wheel not found under $TRT_DIR/python" >&2
  ls -1 "$TRT_DIR/python" || true
  exit 1
fi
/root/miniconda3/bin/pip install "$WHEEL"
python -c "import tensorrt as trt; print('TensorRT', trt.__version__)"
"$TRT_DIR/bin/trtexec" --version 2>&1 | head -3
