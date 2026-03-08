#!/bin/bash

# 设置环境
source /home/xg_41806/miniconda3/etc/profile.d/conda.sh
conda activate mlfold

# 运行参数
ABMPNN_CHECKPOINT="ProteinMPNN/model_weights/"
FOLDER_WITH_PDBS=$1
OUTPUT_DIR=$2
POSITION_FIXED=$3
CHAINS_TO_DESIGN="C"
NUM_SEQ_PER_TARGET=8
SAMPLING_TEMP=0.4

# 指定要使用的 GPU ID 列表，例如 "0 1 2 3"
# 如果想用所有卡，可以手动写：GPU_LIST=(0 1 2 3)
GPU_LIST=(0 1 2 3 4 5 6 7)
NUM_WORKERS=${#GPU_LIST[@]}

echo "Starting $NUM_WORKERS workers on GPUs: ${GPU_LIST[*]}"

for i in "${!GPU_LIST[@]}"; do
    GPU_ID=${GPU_LIST[$i]}
    
    # 后台并行运行 (注意结尾的 &)
    CUDA_VISIBLE_DEVICES=$GPU_ID python ProteinMPNN/protein_mpnn_run.py \
        --path_to_model_weights "$ABMPNN_CHECKPOINT" \
        --model_name "abmpnn" \
        --folder_with_pdbs "$FOLDER_WITH_PDBS" \
        --out_folder "$OUTPUT_DIR" \
        --chain_list "$CHAINS_TO_DESIGN" \
        --position_list "$POSITION_FIXED" \
        --num_seq_per_target "$NUM_SEQ_PER_TARGET" \
        --sampling_temp "$SAMPLING_TEMP" \
        --seed 37 \
        --batch_size "$NUM_SEQ_PER_TARGET" \
        --omit_AAs C \
        --worker_id $i \
        --num_workers $NUM_WORKERS &
done

# 等待所有后台任务结束
wait
echo "All jobs finished."
