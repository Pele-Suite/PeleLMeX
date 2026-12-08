#!/usr/bin/env bash
# Builds hypre into ~/.cache/hypre-install, for the hypre configurations of
# PeleLMeX-CI's Tests (PelePhysics' pele-tests.yml, through its setup-deps
# action). Run only when the cache misses: the cache key (install_key in
# ci.yml) holds the version, and setup-deps appends the runner and the MPI
# and compiler versions. Keep HYPRE_VERSION and install_key equal.
set -eo pipefail

HYPRE_VERSION=2.32.0
PREFIX=${HOME}/.cache/hypre-install

work=$(mktemp -d)
cd "${work}"
wget -q "https://github.com/hypre-space/hypre/archive/refs/tags/v${HYPRE_VERSION}.tar.gz"
tar xfz "v${HYPRE_VERSION}.tar.gz"
cd "hypre-${HYPRE_VERSION}/src"
# hypre's C sources typedef bool: keep C17 for compilers defaulting to C23
./configure --prefix="${PREFIX}" --with-cxxstandard=17 CFLAGS="-O2 -std=gnu17"
make -j "$(getconf _NPROCESSORS_ONLN)"
make install
