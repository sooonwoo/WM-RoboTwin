#!/usr/bin/env bash
set -euo pipefail

python -m pip install torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu128

if ! python -m pip install https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.7.16/flash_attn-2.8.3+cu128torch2.9-cp310-cp310-linux_x86_64.whl; then
  python -m pip install flash-attn==2.8.3 --no-build-isolation
fi

python -m pip install -r wa-requirements-rest.txt
