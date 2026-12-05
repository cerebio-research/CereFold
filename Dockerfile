ARG BASE_IMAGE=nvcr.io/nvidia/cuda:12.6.3-devel-ubuntu22.04@sha256:d49bb8a4ff97fb5fe477947a3f02aa8c0a53eae77e11f00ec28618a0bcaa2ad1
FROM ${BASE_IMAGE} AS system
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive \
    CEREFOLD_ROOT=/opt/cerefold \
    CEREFOLD_CONDA_ROOT=/opt/cerefold-conda \
    CEREFOLD_ENVS_DIR=/opt/cerefold-envs \
    PYTHONNOUSERSITE=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    LAYERNORM_TYPE=torch \
    TORCH_CUDA_ARCH_LIST=8.0 \
    MAX_JOBS=4
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential ca-certificates curl git hmmer kalign \
      libglib2.0-0 libgl1 libxrender1 pkg-config tini tzdata \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/cerefold
COPY scripts/bootstrap_conda.sh scripts/bootstrap_conda.sh
RUN bash scripts/bootstrap_conda.sh
ENV PATH=/opt/cerefold-envs/cerefold-control/bin:/opt/cerefold-conda/bin:/usr/local/cuda/bin:${PATH}

FROM system AS environments
COPY envs envs
COPY scripts/setup_envs.sh scripts/setup_envs.sh
# Install independent interpreters and pinned runtime dependencies first.
RUN --mount=type=cache,target=/var/cache/cerefold-pip \
    CEREFOLD_PIP_CACHE=/var/cache/cerefold-pip bash scripts/setup_envs.sh --dependencies-only \
    && conda clean --all --yes

FROM environments AS runtime
# OST 2.8 links the Ubuntu 22.04 TIFF ABI; Conda's newer libtiff provides
# libtiff.so.6 and does not satisfy this dependency.
RUN apt-get update && apt-get install -y --no-install-recommends libtiff5 \
    && rm -rf /var/lib/apt/lists/*
COPY . /opt/cerefold
RUN chmod -R a+rX /opt/cerefold \
    && bash scripts/setup_envs.sh --sources-only \
    && bash scripts/check_envs.sh --cpu \
    && setpriv --reuid=65534 --regid=65534 --clear-groups \
       /opt/cerefold-envs/cerefold-control/bin/python -c \
       'from pathlib import Path; [p.open("rb").read(1) for p in Path("/opt/cerefold").rglob("*") if p.is_file()]' \
    && mkdir -p /cache /outputs /data /weights \
    && chmod 1777 /cache /outputs
ENV XDG_CACHE_HOME=/cache \
    TORCH_EXTENSIONS_DIR=/cache/torch_extensions \
    TRITON_CACHE_DIR=/cache/triton \
    MPLCONFIGDIR=/cache/matplotlib \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1
ENTRYPOINT ["/usr/bin/tini", "--", "/opt/cerefold/docker/entrypoint.sh"]
CMD ["doctor", "--cpu"]
