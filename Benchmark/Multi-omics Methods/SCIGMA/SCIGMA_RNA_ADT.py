
from scigma_core.SCIGMA import SCIGMA, connectivity
from scigma_core.data import load_data, preprocessing
from scigma_core.utils import clustering

import numpy as np
import matplotlib.pyplot as plt
import scanpy as sc
import anndata
import torch
import os
import pandas as pd
import time

# rna, pro = load_data()

# read data
file_fold = '../../00_data/09_Human_skin/' #please replace 'file_fold' with the download path

rna = sc.read_h5ad(file_fold + 'adata_RNA.h5ad')
pro = sc.read_h5ad(file_fold + 'adata_ADT.h5ad')
rna.var_names_make_unique()
pro.var_names_make_unique()

output_dir = "results/09_Human_skin"

# n_clusters = len(np.unique(adata_omics1.obs['ground_truth']))   
n_clusters = 10
print("===========n_clusters:{}=========".format(n_clusters))    

print(rna)

# preprocess into dict
data_dict = preprocessing(rna, pro, datatype='SPOTS', n_neighbors=6, feat_neighbors=6)

rna.obsm['spatial'] = np.rot90(np.rot90(np.rot90(np.array(rna.obsm['spatial'])).T).T).T
rna.obsm['spatial'][:,1] = -1*rna.obsm['spatial'][:,1]

pro.obsm['spatial'] = np.rot90(np.rot90(np.rot90(np.array(pro.obsm['spatial'])).T).T).T
pro.obsm['spatial'][:,1] = -1*pro.obsm['spatial'][:,1]

connectivities1 = connectivity(np.where(data_dict['adata_omics1'].X>0, data_dict['adata_omics1'].X, 0), 1)
connectivities2 = connectivity(np.where(data_dict['adata_omics2'].X>0, data_dict['adata_omics2'].X, 0), 1)
connectivities = list(set(connectivities1).intersection(set(connectivities2)))

# clear cache and initialize model
seed = 1303

batch_size = min(2000, rna.n_obs)

for run_id in range(10):
    print(f"\n=================== Run {run_id+1}/{10} =================")
    start_time = time.time()

    model = SCIGMA(data_dict, seed_num=seed, device=torch.device('cuda:0'), dim_output=20,
                   weight_decay=1e-2, batch_size = batch_size, recon_weight1=1, recon_weight2=1, 
                   contrastive_weight1=1, contrastive_weight2=1, clr_weight=0.3, 
                   learning_rate=1e-3, downweight=0, connectivities=connectivities)

    output = model.train(300)
    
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
