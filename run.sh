#!/bin/bash
set -e

: "${NODES:=1}"
: "${PARTITION:=mc}"
: "${GPUS_PER_NODE:=1}"
: "${RANKS_PER_NODE:=1}"

# Host-buffer MPI uses native InfiniBand; TCP data fallback is disabled.
: "${UCX_TLS:=rc,sm,self}"
: "${UCX_NET_DEVICES:=mlx5_0:1}"
: "${UCX_MEMTYPE_CACHE:=n}"
export UCX_TLS UCX_NET_DEVICES UCX_MEMTYPE_CACHE

salloc --partition="$PARTITION" --nodes="$NODES" --ntasks-per-node="$RANKS_PER_NODE" \
  --exclusive --gres="gpu:$GPUS_PER_NODE" --time=00:02:00 \
  mpirun --bind-to none --mca pml ucx --mca osc ucx --mca btl self \
    --mca oob_tcp_if_exclude lo,docker0 \
    -x UCX_TLS -x UCX_NET_DEVICES -x UCX_MEMTYPE_CACHE \
    --np "$((NODES * RANKS_PER_NODE))" --map-by "ppr:${RANKS_PER_NODE}:node" \
    ./main "$@"
