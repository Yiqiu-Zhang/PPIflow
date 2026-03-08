# cdr interface ratio >= 0.6
import pandas as pd
import os,shutil

project_dir = "/cpfs01/projects-HDD/cfff-006de2cc6da4_HDD/xg_41806/PPIFlow/AHSP_design/PPIflow"
df=pd.read_csv(f'{project_dir}/sample_metrics.csv')
df_f=df[df['cdr_interface_ratio']>=0.6]
print(df_f.shape)

out_dir = f'{project_dir}/filtered_links'
os.makedirs(out_dir, exist_ok=True)

df_f.apply(lambda row: shutil.copy(os.path.abspath(row['pdb_path']), 
                                  os.path.join(out_dir, row['sample'])), axis=1)

print(f"Linked {len(df_f)} files to {out_dir}")