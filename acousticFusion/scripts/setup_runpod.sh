#!/usr/bin/env bash
# Run inside an Ubuntu NVIDIA pod. Keep the pod image's Python environment intact.
set -euo pipefail
project_dir=$(cd -- "$(dirname -- "$0")/.." && pwd)
venv_dir=${VENV_DIR:-"$project_dir/.venv"}
if [[ $(uname -s) != Linux || $(uname -m) != x86_64 ]]; then
    echo "The pinned CUDA wheels require Linux x86_64." >&2
    exit 1
fi
nvidia-smi -L

if [[ ! -x "$venv_dir/bin/python" ]]; then
    if command -v "${PYTHON:-python3.12}" >/dev/null; then
        "${PYTHON:-python3.12}" -m venv "$venv_dir"
    else
        # Older Ubuntu pod images may have only Python 3.10 or 3.11.
        bootstrap=$(mktemp -d)
        trap 'rm -rf -- "$bootstrap"' EXIT
        python3 -m pip install --disable-pip-version-check --target "$bootstrap" uv==0.9.18
        export UV_PYTHON_INSTALL_DIR="$venv_dir.python"
        export UV_CACHE_DIR="$bootstrap/cache"
        "$bootstrap/bin/uv" python install --no-bin 3.12.3
        "$bootstrap/bin/uv" venv --seed --managed-python --python 3.12.3 "$venv_dir"
    fi
fi
"$venv_dir/bin/python" -c 'import sys; assert sys.version_info[:2] == (3, 12) and sys.prefix != sys.base_prefix, "Use a Python 3.12 virtual environment"'
"$venv_dir/bin/python" -m pip install --index-url https://pypi.org/simple --only-binary=:all: -r "$project_dir/requirements.txt"
"$venv_dir/bin/python" -m pip check
"$venv_dir/bin/python" - <<'PY'
import matplotlib
import numpy
import torch
if torch.__version__ != "2.10.0+cu128" or torch.version.cuda != "12.8" or not torch.cuda.is_available():
    raise SystemExit(f"Expected usable PyTorch 2.10.0+cu128. Found {torch.__version__}, CUDA {torch.version.cuda}. Check the host driver and GPU access.")
print(f"Ready: PyTorch {torch.__version__}, NumPy {numpy.__version__}, Matplotlib {matplotlib.__version__}")
PY
printf 'Activate with: source %q/bin/activate\n' "$venv_dir"
