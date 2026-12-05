#!/usr/bin/env bash
set -euo pipefail
# Run as root on Ubuntu 22.04 before a native Conda installation.
if [[ $(id -u) != 0 ]]; then
  echo 'Run with sudo: sudo bash scripts/setup_system.sh' >&2
  exit 1
fi
apt-get update
apt-get install -y --no-install-recommends \
  build-essential ca-certificates curl git hmmer kalign \
  libglib2.0-0 libgl1 libxrender1 libtiff5 pkg-config tini tzdata
