#!/usr/bin/env bash
set -eu
script_dir="$(cd -- "$(dirname -- "$0")" && pwd -P)"
project_dir="$HOME/Documents/repos/ICASIS2027"
study_python="$HOME/venvs/venv/bin/python"
if [ "$script_dir" != "$project_dir/acousticFusion/scripts" ]; then
    python3 "$script_dir/import_checkpoint.py" --repo "$project_dir"
    if [ -d "$script_dir/../data/audio" ]; then
        set -- --audio-dir "$script_dir/../data/audio" "$@"
    fi
fi
cd "$project_dir/acousticFusion"
exec "$study_python" scripts/study.py all --publish "$@"
