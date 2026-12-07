ARG UBUNTU_VERSION=24.04
ARG CUDA_VERSION
FROM docker.io/nvidia/cuda:${CUDA_VERSION}-devel-ubuntu${UBUNTU_VERSION}
ENV LANG C.UTF-8
ENV LC_ALL C.UTF-8

ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update -qq && \
    apt-get install -qq -y --no-install-recommends \
    gfortran \
    g++ \
    gcc \
    strace \
    build-essential \
    tar \
    wget \
    curl \
    cmake \
    ca-certificates \
    zlib1g-dev \
    libssl-dev \
    libbz2-dev \
    libsqlite3-dev \
    llvm \
    libncurses5-dev \
    libncursesw5-dev \
    xz-utils \
    tk-dev \
    libffi-dev \
    libevent-dev \
    libhwloc-dev \
    liblzma-dev \
    libreadline-dev \
    python3-dev \
    python3-pip \
    git \
    rustc \
    htop && \
    rm -rf /var/lib/apt/lists/*

# CUDA-aware Open MPI, without the Slingshot stack (libfabric/cxi, xpmem, gdrcopy): the MPI
# tests run on a single node, launched with the container's own mpiexec, so the shared-memory
# transport is enough.
# CUDA support lives in run-time loadable components (accelerator-cuda, btl-smcuda, ...),
# so libmpi does not depend on the CUDA driver, which is not available at image build time
# (the driver stubs are only used to build those components).
ARG OMPI_VERSION=5.0.10
# SHA-256 published on https://www.open-mpi.org/software/ompi/v5.0/ (update with OMPI_VERSION)
ARG OMPI_SHA256=5692cc80554a7117c99eaa725d35100edd8bbf73423a5e265ff867979192df7d
ARG MPI_PATH=/usr/local
RUN set -eux; \
    curl -fsSL "https://download.open-mpi.org/release/open-mpi/v${OMPI_VERSION%.*}/openmpi-${OMPI_VERSION}.tar.gz" -o /tmp/ompi.tar.gz; \
    echo "${OMPI_SHA256}  /tmp/ompi.tar.gz" | sha256sum -c -; \
    tar -C /tmp -xzf /tmp/ompi.tar.gz; \
    cd "/tmp/openmpi-${OMPI_VERSION}"; \
    ./configure \
      --prefix=${MPI_PATH} \
      --disable-mpi-fortran \
      --with-libevent=external \
      --with-hwloc=external \
      --with-pmix=internal \
      --with-prrte=internal \
      --with-cuda=/usr/local/cuda \
      --with-cuda-libdir=/usr/local/cuda/lib64/stubs; \
    make -j"$(nproc)" install; \
    cd /; \
    rm -rf "/tmp/openmpi-${OMPI_VERSION}" /tmp/ompi.tar.gz; \
    ldconfig; \
    # fail the image build if the CUDA component was not built (it is only loadable on
    # GPU nodes, so the run-time check with .cscs-ci/check_mpi_cuda.c is done in the test job)
    test -f ${MPI_PATH}/lib/openmpi/mca_accelerator_cuda.so; \
    # the MPI libraries (libmpi, libopen-pal, ...) must not depend on driver libraries that
    # only exist as stubs at build time
    for lib in ${MPI_PATH}/lib/lib*.so; do \
      if readelf -d "$lib" | grep -E 'libcuda|libnvidia-ml'; then \
        echo "$lib depends on NVIDIA driver libraries" >&2; exit 1; \
      fi; \
    done; \
    ompi_info --version

ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility

ENV CXX=${MPI_PATH}/bin/mpicxx
ENV CC=${MPI_PATH}/bin/mpicc

ENV CUDA_HOME /usr/local/cuda
ARG CUDA_ARCH
ENV CUDA_ARCH=${CUDA_ARCH}
