import pandas as pd
import os,shutil
df=pd.read_csv('/cpfs01/projects-HDD/cfff-006de2cc6da4_HDD/xg_41806/PPIFlow/AHSP_design/af3score/af3score_base_outputs/af3score_metrics.csv')
df['description'] = df['description'].str.replace(r'^ahsp', 'AHSP', regex=True)
df['pdb_path']='/cpfs01/projects-HDD/cfff-006de2cc6da4_HDD/xg_41806/PPIFlow/AHSP_design/af3score/flowpacker/flowpacker_outputs/run_1/'+df['description']+'.pdb'
df_f=df[df['iptm'] > 0.2]
print(df_f.shape)

out_dir = f'/cpfs01/projects-HDD/cfff-006de2cc6da4_HDD/xg_41806/PPIFlow/AHSP_design/af3score/filtered_links'
os.makedirs(out_dir, exist_ok=True)

df_f.apply(lambda row: os.link(os.path.abspath(row['pdb_path']), 
                                  os.path.join(out_dir, row['description']+'.pdb')), axis=1)

print(f"Linked {len(df_f)} files to {out_dir}")