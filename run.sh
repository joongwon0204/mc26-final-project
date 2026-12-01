#!/bin/bash
set -e

: "${NODES:=2}"
: "${PARTITION:=mc}"
: "${GPUS_PER_NODE:=4}"
: "${RANKS_PER_NODE:=1}"

# Host-buffer MPI uses native InfiniBand; TCP data fallback is disabled.
: "${UCX_TLS:=rc,sm,self}"
: "${UCX_NET_DEVICES:=mlx5_0:1}"
: "${UCX_MEMTYPE_CACHE:=n}"
export UCX_TLS UCX_NET_DEVICES UCX_MEMTYPE_CACHE

# Engine tuning knobs (forwarded to every rank).
: "${MC_STATS:=0}"
: "${MC_SLOTS:=96}"
: "${MC_T1:=0}"
: "${MC_PREFIX:=1}"
: "${MC_HP_RESERVE:=1}"
: "${MC_GRAPHS:=1}"
: "${MC_CW:=1}"
: "${MC_DISPATCH:=1}"
# load every kernel when the CUDA context is created instead of at its first
# launch inside the timed region (lazy loading stalls the first launches)
: "${CUDA_MODULE_LOADING:=EAGER}"
export CUDA_MODULE_LOADING
export MC_STATS MC_SLOTS MC_T1 MC_PREFIX MC_HP_RESERVE MC_GRAPHS MC_CW MC_DISPATCH

salloc --partition="$PARTITION" --nodes="$NODES" --ntasks-per-node="$RANKS_PER_NODE" \
  --exclusive --gres="gpu:$GPUS_PER_NODE" \
  mpirun --bind-to none --mca pml ucx --mca osc ucx --mca btl self \
    --mca oob_tcp_if_exclude lo,docker0 \
    -x UCX_TLS -x UCX_NET_DEVICES -x UCX_MEMTYPE_CACHE \
    -x MC_STATS -x MC_SLOTS -x MC_T1 -x MC_PREFIX -x MC_HP_RESERVE -x MC_GRAPHS -x MC_CW -x MC_COPYB -x MC_DISPATCH -x MC_COPY_PRIO -x MC_COPY_DMA -x CUDA_MODULE_LOADING \
    --np "$((NODES * RANKS_PER_NODE))" --map-by "ppr:${RANKS_PER_NODE}:node" \
    ./main "$@"
