from scigma_core.SCIGMA import SCIGMA
from scigma_core.data import preprocessing
from scigma_core.utils import clustering

import numpy as np
import scanpy as sc
import torch
import os
import pandas as pd
import time
from os.path import join


# read data
data_dir = '../../00_data/11_Mouse_postnatal_brain_Slice3' #please replace 'data_dir' with the download path
rna = sc.read_h5ad(join(data_dir, 'adata_RNA.h5ad'))
atac = sc.read_h5ad(join(data_dir, 'adata_ATAC.h5ad'))
rna.var_names_make_unique()
atac.var_names_make_unique()

output_dir = "results/11_Mouse_postnatal_brain_Slice3"

# n_clusters = len(np.unique(adata_omics1.obs['ground_truth']))   
n_clusters = 10
print("===========n_clusters:{}=========".format(n_clusters))    

# preprocess into dict
data_dict = preprocessing(rna, atac, datatype='Spatial-ATAC-RNA-seq',n_neighbors=18, feat_neighbors=6)

seed = 5181

batch_size = min(8000, rna.n_obs)

for run_id in range(10):
    print(f"\n=================== Run {run_id+1}/{10} =================")
    start_time = time.time()

    model = SCIGMA(data_dict, seed_num=seed, dim_output=40, device=torch.device('cuda:0'), recon_weight1=1,
                recon_weight2=1, contrastive_weight1=1e-2, contrastive_weight2=1e-2, clr_weight=0.3, 
                batch_size=batch_size, learning_rate=1e-3)

    output = model.train(600)
    
    end_time = time.time()

    adata_combined = rna.copy()
    adata_combined.obsm['emb_latent_omics1'] = output['emb_latent_omics1']
    adata_combined.obsm['emb_latent_omics2'] = output['emb_latent_omics2']
    adata_combined.obsm['emb_combined'] = output['emb_latent_combined']
    adata_combined.obsm['emb_recon_omics1'] = output['emb_recon_omics1']
    adata_combined.obsm['emb_recon_omics2'] = output['emb_recon_omics2']
    adata_combined.obs['invtau'] = output['invtau']
    adata_combined.obs['tau'] = output['tau']
    adata_combined.obsm['attention'] = output['attention']

    tool = 'mclust' # mclust, leiden, and louvain

    # clustering
    if tool == 'mclust':
        clustering(adata_combined, key='emb_combined', add_key='SCIGMA', n_clusters=n_clusters, method=tool, use_pca=False)
    elif tool in ['leiden', 'louvain']:
        clustering(adata_combined, key='emb_combined', add_key='SCIGMA', n_clusters=n_clusters, method=tool, start=0.1, end=2.0, increment=0.01)


    os.makedirs(os.path.join(output_dir, 'latent'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'labels'), exist_ok=True)

    # Save latent features
    latent_features = adata_combined.obsm['emb_combined']
    np.save(os.path.join(output_dir, 'latent', f'latent_{run_id}.npy'), latent_features)

    pre_label = adata_combined.obs["SCIGMA"]
    np.save(os.path.join(output_dir, 'labels', f'labels_{run_id}.npy'), pre_label)

    # Record performance
    log_data = {
        "run_id": run_id,
        "runtime_seconds": end_time - start_time
    }
    pd.DataFrame([log_data]).to_csv(os.path.join(output_dir, f"log_{run_id}.csv"), index=False)


logs = []
for run_id in range(10):
    log_path = os.path.join(output_dir, f"log_{run_id}.csv")
    if os.path.exists(log_path):
        logs.append(pd.read_csv(log_path))
        
if logs:
    pd.concat(logs).to_csv(os.path.join(output_dir, "summary_log.csv"), index=False)

print(f"\nAll experiments completed. Results saved to: {output_dir}")


for i in range(10):
    labels = np.load(os.path.join(output_dir, f'labels/labels_{i}.npy'), allow_pickle=True)
    print(len(np.unique(labels)))
