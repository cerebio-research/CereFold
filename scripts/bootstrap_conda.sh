#!/usr/bin/env bash
set -euo pipefail
prefix=${CEREFOLD_CONDA_ROOT:-"$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/.conda"}
version=25.3.1-0
checksum=376b160ed8130820db0ab0f3826ac1fc85923647f75c1b8231166e3d559ab768
url=${CEREFOLD_MINIFORGE_URL:-"https://github.com/conda-forge/miniforge/releases/download/${version}/Miniforge3-${version}-Linux-x86_64.sh"}
[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || {
  echo 'This release currently supports Linux x86_64.' >&2; exit 2;
}
if [[ -x "$prefix/bin/conda" ]]; then
  "$prefix/bin/conda" --version
  exit 0
fi
if [[ -n "${CEREFOLD_MINIFORGE_INSTALLER:-}" ]]; then
  installer="$CEREFOLD_MINIFORGE_INSTALLER"
else
  installer=$(mktemp --suffix=.sh)
  trap 'rm -f "$installer"' EXIT
  curl --fail --location --retry 5 --connect-timeout 30 "$url" --output "$installer"
fi
echo "$checksum  $installer" | sha256sum --check -
bash "$installer" -b -p "$prefix"
"$prefix/bin/conda" --version
