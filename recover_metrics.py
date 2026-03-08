import os
import argparse
import pandas as pd
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

try:
    from analysis.antibody_metric import (
        filter_pdb_by_bfactor,
        calc_rmsd,
        detect_backbone_clash,
        get_interface_residues,
        calc_hotspot_coverage,
        calc_mdtraj_metrics,
        get_chain_sasa,
        parse_pdb_and_get_cdr,
    )
except ImportError:
    logger.error("Could not import analysis.antibody_metric. Make sure you are running this script from the project root.")
    exit(1)

def process_single_pdb(args):
    pdb_path, framework_pdb, antigen_chain, heavy_chain, light_chain = args
    pdb_file = os.path.basename(pdb_path)
    
    test_metric = {}
    test_metric["sample"] = pdb_file
    test_metric["pdb_path"] = pdb_path

    # Temporary file for filtered PDB (used for RMSD)
    # Use a unique name to avoid collisions in multiprocessing
    temp_filtered_pdb = pdb_path.replace(".pdb", f"_filtered_{os.getpid()}.pdb")

    try:
        # 1. RMSD (requires filtering by b-factor)
        filter_pdb_by_bfactor(pdb_path, temp_filtered_pdb)
        rmsd = calc_rmsd(temp_filtered_pdb, framework_pdb)
        test_metric["rmsd_framework"] = rmsd
    except Exception as e:
        # logger.warning(f"Error calculating RMSD for {pdb_file}: {e}")
        test_metric["rmsd_framework"] = None
    finally:
        if os.path.exists(temp_filtered_pdb):
            os.remove(temp_filtered_pdb)

    try:
        # 2. Clash
        has_clash = detect_backbone_clash(pdb_path)
        test_metric["has_clash"] = has_clash
    except Exception as e:
        # logger.warning(f"Error calculating clash for {pdb_file}: {e}")
        test_metric["has_clash"] = None

    try:
        # 3. Interface Residues
        (
            interface_residues,
            cdr_interface_residues,
            cdr_interface_ratio,
        ) = get_interface_residues(pdb_path, 10, heavy_chain, light_chain)
        test_metric["interface_residues"] = interface_residues
        test_metric["cdr_interface_residues"] = cdr_interface_residues
        test_metric["cdr_interface_ratio"] = cdr_interface_ratio
    except Exception as e:
        # logger.warning(f"Error calculating interface residues for {pdb_file}: {e}")
        pass

    try:
        # 4. Hotspot Coverage
        hotspot_coverage, hotspot_list = calc_hotspot_coverage(
            pdb_path, antigen_chain, heavy_chain, light_chain
        )
        test_metric["hotspot_coverage"] = hotspot_coverage
        test_metric["coverage_hotspot_list"] = hotspot_list
    except Exception as e:
        # logger.warning(f"Error calculating hotspot coverage for {pdb_file}: {e}")
        pass

    try:
        # 5. CDRs
        cdr_dict = parse_pdb_and_get_cdr(pdb_path, heavy_chain, light_chain)
        test_metric.update(cdr_dict)
    except Exception as e:
        # logger.warning(f"Error parsing CDRs for {pdb_file}: {e}")
        pass

    try:
        # 6. MDTraj Metrics
        mdtraj_metrics_all_chains = calc_mdtraj_metrics(pdb_path)
        if isinstance(mdtraj_metrics_all_chains, dict):
            for chain_id, chain_metrics in mdtraj_metrics_all_chains.items():
                for metric_name, metric_value in chain_metrics.items():
                    test_metric[f"chain_{chain_id}_{metric_name}"] = metric_value
    except Exception as e:
        # logger.warning(f"Error calculating MDTraj metrics for {pdb_file}: {e}")
        pass

    try:
        # 7. SASA
        sasa = get_chain_sasa(pdb_path, antigen_chain, heavy_chain, light_chain)
        test_metric["dsasa"] = sasa
    except Exception as e:
        # logger.warning(f"Error calculating SASA for {pdb_file}: {e}")
        pass

    return test_metric

def main():
    parser = argparse.ArgumentParser(description="Recalculate metrics for generated PDBs")
    parser.add_argument("--pdb_dir", type=str, required=True, help="Directory containing PDB files")
    parser.add_argument("--framework_pdb", type=str, required=True, help="Path to framework PDB for RMSD calculation")
    parser.add_argument("--antigen_chain", type=str, required=True, help="Antigen chain ID")
    parser.add_argument("--heavy_chain", type=str, required=True, help="Heavy chain ID")
    parser.add_argument("--light_chain", type=str, default=None, help="Light chain ID (optional)")
    parser.add_argument("--output_csv", type=str, default="sample_metrics.csv", help="Output CSV filename")
    parser.add_argument("--num_workers", type=int, default=os.cpu_count(), help="Number of worker processes")
    
    args = parser.parse_args()

    if not os.path.exists(args.pdb_dir):
        logger.error(f"PDB directory not found: {args.pdb_dir}")
        return

    # Filter for .pdb files and exclude temporary/filtered files
    pdb_files = [f for f in os.listdir(args.pdb_dir) if f.endswith(".pdb") and "filtered" not in f]
    logger.info(f"Found {len(pdb_files)} PDB files in {args.pdb_dir}")

    tasks = []
    for f in pdb_files:
        pdb_path = os.path.join(args.pdb_dir, f)
        tasks.append((pdb_path, args.framework_pdb, args.antigen_chain, args.heavy_chain, args.light_chain))

    metrics_list = []
    
    # Use multiprocessing
    with ProcessPoolExecutor(max_workers=args.num_workers) as executor:
        futures = {executor.submit(process_single_pdb, task): task for task in tasks}
        
        for future in tqdm(as_completed(futures), total=len(tasks), desc="Processing PDBs"):
            result = future.result()
            if result:
                metrics_list.append(result)

    if metrics_list:
        df = pd.DataFrame(metrics_list)
        output_path = os.path.join(args.pdb_dir, args.output_csv)
        df.to_csv(output_path, index=False, float_format="%.4f")
        logger.info(f"Successfully saved metrics to {output_path}")
    else:
        logger.warning("No metrics calculated.")

if __name__ == "__main__":
    main()
