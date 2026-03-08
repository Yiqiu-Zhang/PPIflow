#!/bin/bash

# Function to display usage information
usage() {
    echo "Usage: $0 <input_pdb_dir> <csv_file> <output_dir>"
    echo ""
    echo "Arguments:"
    echo "  input_pdb_dir   Directory containing input PDB files"
    echo "  csv_file        Path to CSV file (columns: link_name,seq,seq_idx)"
    echo "  output_dir      Directory to store the results"
    echo ""
    exit 1
}

# Check if correct number of arguments is provided
if [ "$#" -ne 3 ]; then
    usage
fi

REPO='demo_scripts/flowpacker_af3score'
# Download URL: https://github.com/Mingchenchen/AF3Score/releases/tag/v2.0.0
AF3SCORE_REPO="AF3Score-main"

# 请修改为你的 Flowpacker 配置文件路径 (base.yaml)
FLOWPACKER_CONFIG="flowpacker-main/config/inference/base.yaml"
# 请修改为你的 Python 解释器路径 (或者直接用 python)
PYTHON_EXEC="python"

echo "========== Job started at: $(date) =========="
start_time=$(date +%s)

input_pdb_dir=$1        # e.g. input
csv_file=$2             # link_name,seq,seq_idx
output_dir=$3
gpu_list="0,1,2,3,4,5,6,7"

# Parse GPU list
IFS=',' read -r -a GPUS <<< "$gpu_list"
num_gpus=${#GPUS[@]}
echo "Using GPUs: ${GPUS[*]} (Total: $num_gpus)"
num_of_jobs=$num_gpus

# !!!!!!!!!!!!!!!!! Run Flowpacker !!!!!!!!!!!!!!!!!!!!!!!!!!!

# Create directories required for flowpacker
output_flowpacker_base="$output_dir/flowpacker"
mkdir -p "$output_flowpacker_base"

flowpacker_input_pdb_batch="$output_flowpacker_base/input_pdb_batch"
output_dir_yml="$output_flowpacker_base/batch_yml"
output_dir_flowpacker="$output_flowpacker_base/flowpacker_outputs"
flowpacker_log="$output_flowpacker_base/logs"

# Create output directories
mkdir -p "$flowpacker_input_pdb_batch" "$output_dir_yml" "$output_dir_flowpacker" "$flowpacker_log"

# Step 1: Split batch
# $PYTHON_EXEC $REPO/1-split_batch.py \
#   --base_path "$input_pdb_dir" \
#   --output_folder_base "$flowpacker_input_pdb_batch" \
#   --num_of_jobs "$num_of_jobs"

# Step 2: Write batch folder to batch yml
# $PYTHON_EXEC $REPO/2-run_flowpacker.py \
#   --base_pdb_path "$flowpacker_input_pdb_batch" \
#   --output_yaml_dir "$output_dir_yml" \
#   --base_yaml_path "$FLOWPACKER_CONFIG"

# Step 3: Submit flowpacker jobs

# counter=0
# for subfolder in "$flowpacker_input_pdb_batch"/*; do
#   if [ -d "$subfolder" ]; then
#     folder_name=$(basename "$subfolder")
#     echo "Processing subdirectory: $folder_name"
#     gpu_index=$((counter % num_gpus))
#     gpu_id=${GPUS[$gpu_index]}

#     CUDA_VISIBLE_DEVICES=$gpu_id bash $REPO/3-submit_flowpacker_gpu_jobs.sh \
#       "$output_dir_yml/${folder_name}.yml" \
#       "$output_dir_flowpacker" \
#       "$csv_file" > "$flowpacker_log/${folder_name}.out" 2>&1 &
    
#     sleep 0.05
#     counter=$((counter + 1))
#   fi
# done

# Step 4: Wait for all tasks to complete
# echo "Waiting for all flowpacker tasks to complete..."

# wait
# echo "All flowpacker tasks completed"

echo "All flowpacker tasks completed, starting af3score"


# !!!!!!!!!!!!!!!!! Run prepare_af3score !!!!!!!!!!!!!!!!!!!!!!!!!!!

# Create directories required for af3score
output_af3score_base="$output_dir/af3score_base_outputs"
mkdir -p "$output_af3score_base"

af3_input_batch="$output_af3score_base/af3_input_batch"
output_dir_cif="$output_af3score_base/single_chain_cif"
save_csv="$output_af3score_base/single_seq.csv"
output_dir_json="$output_af3score_base/json"
output_dir_jax="$af3_input_batch/jax"
output_dir_af3score="$output_af3score_base/af3score_outputs"
metric_csv="$output_af3score_base/af3score_metrics.csv"
jax_log_dir="$output_af3score_base/logs/jax"
af3score_log_dir="$output_af3score_base/logs/af3score"


# Create output directories
mkdir -p "$af3_input_batch" "$output_dir_cif" "$output_dir_jax"  "$output_dir_json" "$output_dir_af3score" "$jax_log_dir" "$af3score_log_dir"

# Create a subset of run_1 (first 70 files) for testing
run_1_src="$output_dir_flowpacker/run_1"
# echo "Creating subset of run_1 (first 70 files) for testing..."
# run_1_dst="$output_dir_flowpacker/run_1_test_subset"
# rm -rf "$run_1_dst"
# mkdir -p "$run_1_dst"
# 
# find "$run_1_src" -maxdepth 1 -name "*.pdb" | sort | head -n 70 | xargs -I {} cp {} "$run_1_dst/"

# Step 1: get seq, json and split batch by length
echo "Step 1: get seq, json and split batch by length"

# Clean up old batches to avoid counting previous runs
# if [ -d "$af3_input_batch" ]; then
#     rm -rf "$af3_input_batch"
#     mkdir -p "$af3_input_batch" "$output_dir_jax"
# fi

# $PYTHON_EXEC $REPO/4.1-prepare_get_json.py \
#       --input_dir "$run_1_src" \
#       --output_dir_cif "$output_dir_cif" \
#       --save_csv "$save_csv" \
#       --output_dir_json "$output_dir_json" \
#       --batch_dir "$af3_input_batch" \
#       --num_jobs "$num_of_jobs"

# =========== Step 2: Submit prepare_jax jobs ===========
echo "Step 2: Submit prepare_jax jobs"
# counter=0
# for subfolder in "$af3_input_batch"/pdb/*; do
#   if [ -d "$subfolder" ]; then
#     folder_name=$(basename "$subfolder")
#     echo "Preparing: $folder_name"
#     gpu_index=$((counter % num_gpus))
#     gpu_id=${GPUS[$gpu_index]}
#
#     CUDA_VISIBLE_DEVICES=$gpu_id bash $REPO/4.2-submit_prepare_jax.sh \
#       "$subfolder" \
#       "$output_dir_jax/$folder_name" > "$jax_log_dir/${folder_name}.out" 2>&1 &
#
#     sleep 0.05
#     counter=$((counter + 1))
#     if [ $((counter % num_gpus)) -eq 0 ]; then
#       wait
#     fi
#   fi
# done




# =========== Step 3: Wait for all prepare_af3score tasks to complete ===========
echo "Step 3: Waiting for all prepare_jax to complete..."
# wait
echo "All prepare_jax tasks completed"


# =========== Check quantity of generated h5 files ===========
echo "Checking h5 file generation status..."

# Iterate through all batch folders
# for subfolder in "$af3_input_batch"/pdb/*; do
#   if [ -d "$subfolder" ]; then
#     folder_name=$(basename "$subfolder")
#     pdb_dir="$subfolder"
#     h5_dir="$output_dir_jax/$folder_name"
#
#     # Get pdb and h5 filenames (remove extensions)
#     pdb_names=($(find "$pdb_dir" -name "*.pdb" -exec basename {} .pdb \; | sort))
#     h5_names=($(find "$h5_dir" -name "*.h5" -exec basename {} .h5 \; | sort))
#
#     # Convert to string set for comparison
#     missing=()
#     for name in "${pdb_names[@]}"; do
#       if ! printf "%s\n" "${h5_names[@]}" | grep -qx "$name"; then
#         missing+=("$name")
#       fi
#     done
#
#     if [ "${#missing[@]}" -eq 0 ]; then
#       echo "$folder_name: All h5 files generated (${#pdb_names[@]} files)"
#     else
#       echo "$folder_name: Missing ${#missing[@]} h5 files:"
#       for miss in "${missing[@]}"; do
#         echo "    - $miss"
#       done
#     fi
#   fi
# done



 # =========== Step 4: Submit af3score GPU inference jobs ===========
echo "Step 4: Submit af3score inference jobs"
# counter=0
# for subfolder in "$af3_input_batch"/json/*; do
#   if [ -d "$subfolder" ]; then
#     folder_name=$(basename "$subfolder")
#     echo "Inference: $folder_name"
#     gpu_index=$((counter % num_gpus))
#     gpu_id=${GPUS[$gpu_index]}
#
#     CUDA_VISIBLE_DEVICES=$gpu_id bash $REPO/5-submit_af3score.sh \
#       "$af3_input_batch/json/$folder_name" \
#       "$af3_input_batch/jax/$folder_name" \
#       "$output_dir_af3score" > "$af3score_log_dir/${folder_name}.out" 2>&1 &
#
#     sleep 0.05
#     counter=$((counter + 1))
#     if [ $((counter % num_gpus)) -eq 0 ]; then
#       wait
#     fi
#   fi
# done

 # =========== Step 5: Wait for all af3score tasks to complete ===========
echo "Step 5: Waiting for all af3score inference tasks to complete..."
# wait
echo "All af3score GPU inference tasks completed"

echo "All processes completed! Output directory: $output_af3score_base"

# Step 6: Extract all metrics
echo "Step 6: Start extracting metrics..."
python $REPO/easy_get_metrics.py \
 "$output_dir_af3score" \
 "$metric_csv"

# Step 7: Check if csv is complete
expected_count=$(ls "$output_flowpacker_base/after_pdbs"/*pdb 2>/dev/null | wc -l)
# expected_flowpacker_count=$(ls "$save_flowpacker_output_dir"/*pdb 2>/dev/null | wc -l)

echo "$metric_csv"
actual_count=$(cat "$metric_csv" | wc -l)
actual_count=$((actual_count - 1))  # Subtract header row

columns_non_empty=$(python3 <<EOF
import pandas as pd
df = pd.read_csv('$metric_csv')
print(all(df.notna().all()))
EOF
)


if [[ "$actual_count" -eq "$expected_count"  && "$columns_non_empty" == "True" ]]; then
  echo "Check passed: Record count matches and no empty columns, deleting intermediate folders"
  # rm -rf "$output_dir_cif"   "$flowpacker_input_pdb_batch" "$output_dir_json" "$af3_input_batch" "$output_dir_yml" "$flowpacker_input_pdb_batch" "$output_flowpacker_base/after_pdbs_batch"
else
  echo "Check failed: Intermediate folders will not be deleted"
  echo "Expected count: $expected_count, Actual count: $actual_count, All columns non-empty: $columns_non_empty"
fi

# Step 8: Filter results (ranking_score > 0.8)
echo "Step 8: Filtering results (ranking_score > 0.8)..."
filtered_csv="${metric_csv%.*}_filtered.csv"
$PYTHON_EXEC <<EOF
import pandas as pd
try:
    df = pd.read_csv('$metric_csv')
    # Check for ranking_score column (AF3 standard) or rank_score
    target_col = 'ranking_score'
    if target_col not in df.columns:
        if 'rank_score' in df.columns:
            target_col = 'rank_score'
    
    if target_col in df.columns:
        filtered = df[df[target_col] > 0.8]
        filtered.to_csv('$filtered_csv', index=False)
        print(f"Successfully saved filtered results to $filtered_csv")
        print(f"Kept {len(filtered)} out of {len(df)} structures.")
    else:
        print(f"Warning: Could not find 'ranking_score' column. Available: {list(df.columns)}")
except Exception as e:
    print(f"Error filtering CSV: {e}")
EOF

end_time=$(date +%s)
elapsed=$((end_time - start_time))

echo "========== Job finished at: $(date) =========="
echo "========== Total runtime: ${elapsed} seconds =========="