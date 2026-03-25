#!/bin/bash
#SBATCH --nodes=1
#SBATCH --partition=bh_sp5_aisle_c_partial
#SBATCH --exclude=bh-glx-c02u02
#SBATCH --job-name=miguel_quantization
#SBATCH --output=/data/mtairum/tt-metal/quant_%j.out
#SBATCH --error=/data/mtairum/tt-metal/quant_%j.err

# Set environmental variables
export TT_METAL_HOME="/data/${USER}/tt-metal"
export PYTHONPATH="/data/${USER}/tt-metal"
export TT_METAL_SLOW_DISPATCH_MODE=1

cd /data/${USER}/tt-metal
source python_env/bin/activate

tt-smi -glx_reset
sleep 10
python tests/tt_metal/tt_fabric/utils/generate_rank_bindings.py

tt-run --rank-binding bh_4x2_multi_mesh_rank_binding.yaml \
    --mpi-args "--oversubscribe" \
    pytest models/demos/deepseek_v3_b1/tests/unit_tests/test_moe_15_stages.py \
    -v -s -k "test_moe_15_stages"
