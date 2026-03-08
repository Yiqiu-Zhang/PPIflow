#!/usr/bin/env python
"""
Multi-GPU Wrapper for Antibody/Nanobody Sampling

This script splits the sampling task across multiple GPUs by launching separate
sub-processes. It handles:
1. Splitting `samples_per_target` among available GPUs.
2. Running the sampling script in parallel with appropriate CUDA_VISIBLE_DEVICES.
3. Merging the output CSVs and renaming generated files (PDB, PKL) to have continuous indices.

Usage:
    python multi_gpu_sample.py --script sample_antibody_nanobody.py --gpus 0,1,2,3 \
        --samples_per_target 100 --output_dir ./results/my_target --name my_target \
        --antigen_pdb ... [other args]
"""

import argparse
import os
import sys
import subprocess
import shutil
import pandas as pd
import glob
import re
import time
import math
import random

def main():
    parser = argparse.ArgumentParser(description="Multi-GPU wrapper for sampling")
    parser.add_argument("--script", type=str, default="sample_antibody_nanobody.py", help="Path to the sampling script")
    parser.add_argument("--gpus", type=str, default="0", help="Comma-separated GPU IDs (e.g. 0,1,2,3) or 'all'")
    parser.add_argument("--samples_per_target", type=int, required=True, help="Total number of samples to generate")
    parser.add_argument("--output_dir", type=str, required=True, help="Final output directory")
    parser.add_argument("--seed", type=int, default=None, help="Base random seed. If not provided, a random one is generated.")
    
    # Parse known args, keep the rest for the underlying script
    args, script_args = parser.parse_known_args()
    
    # Parse GPU list
    if args.gpus.lower() == "all":
        import torch
        if torch.cuda.is_available():
            num_devices = torch.cuda.device_count()
            gpu_list = list(range(num_devices))
        else:
            print("Error: CUDA not available but --gpus all requested.")
            return
    else:
        gpu_list = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    
    num_gpus = len(gpu_list)
    if num_gpus == 0:
        print("No GPUs specified.")
        return

    # Calculate samples per GPU
    total_samples = args.samples_per_target
    base_samples = total_samples // num_gpus
    remainder = total_samples % num_gpus
    
    samples_per_gpu = [base_samples] * num_gpus
    for i in range(remainder):
        samples_per_gpu[i] += 1
        
    print(f"Running {args.script} on GPUs: {gpu_list}")
    print(f"Total samples: {total_samples}")
    print(f"Allocation: {samples_per_gpu}")
    
    processes = []
    sub_dirs = []
    
    # Extract 'name' argument for file matching (default is 'test_target' in the original script)
    name_arg = "test_target" 
    if "--name" in script_args:
        try:
            idx = script_args.index("--name")
            if idx + 1 < len(script_args):
                name_arg = script_args[idx+1]
        except ValueError:
            pass
            
    # Launch processes
    for i, gpu_id in enumerate(gpu_list):
        if samples_per_gpu[i] == 0:
            continue
            
        sub_dir = os.path.join(args.output_dir, f"gpu_{gpu_id}")
        sub_dirs.append(sub_dir)
        os.makedirs(sub_dir, exist_ok=True)
        
        # Construct command
        cmd = [sys.executable, args.script]
        cmd.extend(script_args)
        cmd.extend(["--samples_per_target", str(samples_per_gpu[i])])
        cmd.extend(["--output_dir", sub_dir])

        # --- Handle Random Seed ---
        # Ensure each GPU gets a unique seed to prevent duplicate samples.
        if args.seed is not None:
            # Use user-provided seed as a base.
            current_seed = args.seed + i
        else:
            # Generate a random base seed if none provided, in the requested range.
            current_seed = random.randint(0, 200) + i
        cmd.extend(["--seed", str(current_seed)])
        # --------------------------
        
        # Environment setup
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        
        print(f"[GPU {gpu_id}] Starting process for {samples_per_gpu[i]} samples (Seed: {current_seed})...")
        
        # Redirect stdout/stderr to log files
        log_path = os.path.join(sub_dir, "run.log")
        log_file = open(log_path, "w")
        p = subprocess.Popen(cmd, env=env, stdout=log_file, stderr=subprocess.STDOUT)
        processes.append((p, log_file))
        
    # Wait for completion
    failed = False
    for p, log_file in processes:
        p.wait()
        log_file.close()
        if p.returncode != 0:
            print(f"Process failed with return code {p.returncode}. Check logs in subdirectories.")
            failed = True
            
    if failed:
        print("Some processes failed. Aborting merge to preserve partial outputs for debugging.")
        sys.exit(1)
            
    print("All processes finished successfully. Merging results...")
    
    # Merge results
    final_input_dir = os.path.join(args.output_dir, "input")
    os.makedirs(final_input_dir, exist_ok=True)
    
    global_offset = 0
    
    # Lists to hold dataframes
    input_dfs = []
    fp_dfs = []
    
    for i, gpu_id in enumerate(gpu_list):
        count = samples_per_gpu[i]
        if count == 0:
            continue
            
        sub_dir = sub_dirs[i]
        sub_input_dir = os.path.join(sub_dir, "input")
        
        # --- 1. Process Input CSVs and Files (Preprocessed Data) ---
        
        # Main Input CSV
        csv_pattern = os.path.join(sub_input_dir, f"*_input.csv")
        csv_files = glob.glob(csv_pattern)
        
        if csv_files:
            csv_file = csv_files[0]
            df = pd.read_csv(csv_file)
            
            # Update paths and IDs in DataFrame
            for idx, row in df.iterrows():
                new_idx = idx + global_offset
                
                # Update ID and PDB Name
                df.at[idx, 'id'] = f"{name_arg}_sample_{new_idx}"
                df.at[idx, 'pdb_name'] = f"{name_arg}_{new_idx}"
                
                # Handle processed_path (.pkl)
                old_path = row['processed_path']
                if os.path.exists(old_path):
                    filename = os.path.basename(old_path)
                    # Rename {name}_sample_{id}.pkl -> {name}_sample_{new_idx}.pkl
                    new_filename = re.sub(r"_sample_\d+\.pkl$", f"_sample_{new_idx}.pkl", filename)
                    new_path = os.path.join(final_input_dir, new_filename)
                    shutil.move(old_path, new_path)
                    df.at[idx, 'processed_path'] = new_path
                
                # Handle associated PDB files in input/ (Antigen/Antibody/Merged)
                # Pattern: *sample_{idx}.pdb
                pdb_files = glob.glob(os.path.join(sub_input_dir, f"*_sample_{idx}.pdb"))
                for pdb_f in pdb_files:
                    fname = os.path.basename(pdb_f)
                    new_fname = re.sub(r"_sample_\d+\.pdb$", f"_sample_{new_idx}.pdb", fname)
                    shutil.move(pdb_f, os.path.join(final_input_dir, new_fname))
            
            input_dfs.append(df)
            
        # Fixed Positions CSV
        fp_csv_pattern = os.path.join(sub_input_dir, f"*_fixed_positions.csv")
        fp_files = glob.glob(fp_csv_pattern)
        if fp_files:
            fp_df = pd.read_csv(fp_files[0])
            # Update pdb_name
            for idx, row in fp_df.iterrows():
                new_idx = idx + global_offset
                fp_df.at[idx, 'pdb_name'] = f"{name_arg}_{new_idx}"
            fp_dfs.append(fp_df)

        # --- 2. Process Output/Generated Files (Inference Results) ---
        # Move everything else from sub_dir to output_dir, renaming numbered files
        
        for root, dirs, files in os.walk(sub_dir):
            if "input" in root: continue # Already handled
            
            rel_path = os.path.relpath(root, sub_dir)
            dest_dir = os.path.join(args.output_dir, rel_path)
            os.makedirs(dest_dir, exist_ok=True)
            
            for f in files:
                if f == "run.log": continue
                
                src_file = os.path.join(root, f)
                new_name = f
                renamed = False
                
                # Regex: underscore + number + extension (e.g. name_0.pdb)
                match = re.search(r"_(\d+)\.(pdb|cif|json|trb|pkl)$", f)
                if match:
                    num = int(match.group(1))
                    if 0 <= num < count: # Sanity check
                        new_num = num + global_offset
                        new_name = f[:match.start(1)] + str(new_num) + f[match.end(1):]
                        renamed = True
                
                # Regex: sample_ + number + extension (e.g. sample_0.pdb)
                if not renamed:
                    match = re.match(r"sample_(\d+)\.(pdb|cif|json|trb|pkl)$", f)
                    if match:
                        num = int(match.group(1))
                        if 0 <= num < count:
                            new_num = num + global_offset
                            new_name = f"sample_{new_num}." + match.group(2)
                            renamed = True
                            
                # Handle config/logs to avoid overwrite
                if not renamed and (f.endswith(".yaml") or f.endswith(".log") or f.endswith(".txt")):
                     base, ext = os.path.splitext(f)
                     new_name = f"{base}_gpu{gpu_id}{ext}"
                
                dest_file = os.path.join(dest_dir, new_name)
                if not os.path.exists(dest_file):
                    shutil.move(src_file, dest_file)
        
        global_offset += count
        shutil.rmtree(sub_dir)
        
    # Save merged CSVs
    if input_dfs:
        final_df = pd.concat(input_dfs, ignore_index=True)
        final_csv_path = os.path.join(final_input_dir, f"{name_arg}_input.csv")
        final_df.to_csv(final_csv_path, index=False)
        print(f"Merged input CSV saved to: {final_csv_path}")
        
    if fp_dfs:
        final_fp_df = pd.concat(fp_dfs, ignore_index=True)
        final_fp_path = os.path.join(final_input_dir, f"{name_arg}_fixed_positions.csv")
        final_fp_df.to_csv(final_fp_path, index=False)
        print(f"Merged fixed_positions CSV saved to: {final_fp_path}")
        
    print(f"Completed. Total samples generated: {global_offset}")

if __name__ == "__main__":
    main()