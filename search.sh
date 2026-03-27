#!/bin/sh

module load Z3

python3 search_dependencies.py \
  "Clang" \
  "CUDA>=11,<13" \
  "cuDNN>=8.9,<9" \
  OpenMPI \
  FFTW.MPI \
  PnetCDF \
  imkl \
  HDF5 \
  "GCC<13" \
  --layout layered \
  --output graph.png \
  --version-match "GCC" "GCCcore" \
  --mutex "GCC" "intel-compilers" \
  --mutex "GCCcore" "intel-compilers" \
  --mutex "NVHPC" "intel-compilers" \
  --mutex "NVHPC" "GCC" \
  --mutex "NVHPC" "GCCcore" \
  --exclude "CUDA/12.3.0" \
  --solve

# unfortunately, pytorch doesn't explicitly support CUDA 12.3, and we have run into some incompatability issues

# HDF5 \
# unfortunately, HDF5 just doesn't play ball with the other modules we want. and since there is a sequential version available already, we just lose performance but stuff still works. 
# We can later maybe compile HDF5 ourselves if need be.


# Version match: --version-match "GCC" "GCCcore" to indicate that GCC and GCCcore are the same version and should be treated as interchangeable for dependency resolution purposes. This is important because some modules might depend on GCC, while others depend on GCCcore, but they are actually the same underlying compiler version. By specifying this, we can ensure that the dependency graph correctly reflects that these modules are compatible with each other.


# Layouts: --layout dot|layered|spring|kamada|spectral|shell|circular
# dot - hierarchical layout, good for showing dependencies
# layered - similar to dot but with better separation of layers
# spring - force-directed layout, good for showing clusters of related dependencies
# kamada - similar to spring but with better handling of large graphs
# spectral - uses eigenvectors of the graph Laplacian, good for showing community structure
# shell - circular layout, good for showing cycles in dependencies
# circular - similar to shell but with better handling of large graphs

# Mutex: --mutex "GCC,Clang" to indicate that GCC and Clang are mutually exclusive (i.e., only one can be used at a time)