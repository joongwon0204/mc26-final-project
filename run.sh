#!/bin/bash
set -e

: "${NODES:=2}"
: "${PARTITION:=mc}"
: "${GPUS_PER_NODE:=4}"
: "${RANKS_PER_NODE:=$GPUS_PER_NODE}"
: "${OMP_NUM_THREADS:=2}"
export OMP_NUM_THREADS

if [ "$RANKS_PER_NODE" -ne "$GPUS_PER_NODE" ]; then
  echo "DP requires one MPI rank per GPU." >&2
  exit 1
fi

# Host-buffer MPI uses native InfiniBand; TCP data fallback is disabled.
: "${UCX_TLS:=rc,sm,self}"
: "${UCX_NET_DEVICES:=mlx5_0:1}"
: "${UCX_MEMTYPE_CACHE:=n}"
export UCX_TLS UCX_NET_DEVICES UCX_MEMTYPE_CACHE

salloc --partition="$PARTITION" --nodes="$NODES" --ntasks-per-node="$RANKS_PER_NODE" \
  --exclusive --gres="gpu:$GPUS_PER_NODE" \
  mpirun --bind-to none --mca pml ucx --mca osc ucx --mca btl self \
    --mca oob_tcp_if_exclude lo,docker0 \
    -x UCX_TLS -x UCX_NET_DEVICES -x UCX_MEMTYPE_CACHE \
    --np "$((NODES * RANKS_PER_NODE))" --map-by "ppr:${RANKS_PER_NODE}:node" \
    ./main "$@"
