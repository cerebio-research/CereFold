#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
conda_root=${CEREFOLD_CONDA_ROOT:-"$root/.conda"}
envs=${CEREFOLD_ENVS_DIR:-"$conda_root/envs"}
mode=all
selected=(cerefold-control cerefold-mol1 cerefold-eval)
while (($#)); do
  case "$1" in
    --dependencies-only) mode=dependencies; shift ;;
    --sources-only) mode=sources; shift ;;
    --env) selected=("${2:?missing environment name}"); shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done
export PYTHONNOUSERSITE=1
export PIP_CACHE_DIR="${CEREFOLD_PIP_CACHE:-$conda_root/pip-cache}"
export PIP_PREFER_BINARY=1
export PIP_RETRIES=10
unset PYTHONPATH PYTHONHOME
[[ -x "$conda_root/bin/conda" ]] || bash "$root/scripts/bootstrap_conda.sh"
mkdir -p "$envs"
for name in "${selected[@]}"; do
  case "$name" in
    cerefold-control|cerefold-mol1|cerefold-eval) ;;
    *) echo "Unsupported environment: $name" >&2; exit 2 ;;
  esac
  prefix="$envs/$name"
  spec="$root/envs/$name.yaml"
  if [[ "$mode" != sources ]]; then
    if [[ ! -x "$prefix/bin/python" ]]; then
      "$conda_root/bin/conda" env create --yes -p "$prefix" -f "$spec"
    else
      "$conda_root/bin/conda" env update -p "$prefix" -f "$spec" --prune
    fi
    "$prefix/bin/python" -m pip check
  fi
  if [[ "$mode" != dependencies ]]; then
    case "$name" in
      cerefold-control)
        build_dir=$(mktemp -d)
        cp "$root/pyproject.toml" "$build_dir/"
        cp -R "$root/src" "$build_dir/src"
        "$prefix/bin/python" -m pip --isolated install --no-deps --no-build-isolation "$build_dir"
        rm -rf "$build_dir"
        printf '%s\n' "$root" > "$prefix/cerefold-root.txt"
        printf '%s\n' "$envs" > "$prefix/cerefold-envs.txt"
        ;;
      cerefold-eval)
        build_dir=$(mktemp -d)
        cp -R "$root/third_party/tinyprot/." "$build_dir/"
        "$prefix/bin/python" -m pip --isolated install --no-deps --no-build-isolation "$build_dir"
        rm -rf "$build_dir"
        ;;
      cerefold-mol1)
        site=$("$prefix/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
        printf '%s\n' "$root/third_party/mol-1-rsi" > "$site/cerefold_model_source.pth"
        ;;
    esac
  fi
done
