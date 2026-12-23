
import os
import scanpy as sc
from os.path import join

import sys
sys.path.insert(0, './..')

from spamosaic.framework import SpaMosaic

os.environ['R_HOME'] = './00_software/anaconda/conda/envs/spaMosaic/lib/R'
os.environ['R_USER'] = './00_software/anaconda/conda/envs/spaMosaic/lib/python3.8/site-packages/rpy2'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'  # for CuBLAS operation and you have CUDA >= 10.2
import spamosaic.utils as utls
from spamosaic.preprocessing import RNA_preprocess, ADT_preprocess, Epigenome_preprocess

import time as time
import psutil
import numpy as np
import pandas as pd


data_dir = './00_data/13_Mouse_postnatal_brain_Slice1'
ad1_rna = sc.read_h5ad(join(data_dir, 'adata_RNA.h5ad'))
ad1_atac = sc.read_h5ad(join(data_dir, 'adata_ATAC.h5ad'))
ad1_rna.var_names_make_unique()
ad1_atac.var_names_make_unique()

output_dir = "results/13_Mouse_postnatal_brain_Slice1"


# n_clusters = len(np.unique(ad1_rna.obs['cell_type']))   
n_clusters = 8
print("=========n_clusters:{}=============".format(n_clusters))     

print(ad1_rna)
print(ad1_atac)


input_dict = {
    'rna': [ad1_rna],
    'atac': [ad1_atac]
}

ad1_rna.obs['src'] = 's1'
ad1_atac.obs['src'] = 's1'


input_key = 'dimred_bc'

RNA_preprocess(input_dict['rna'], batch_corr=True, n_hvg=5000, batch_key='src', key=input_key)
Epigenome_preprocess(input_dict['atac'], batch_corr=True, n_peak=50000, batch_key='src', key=input_key)


for run_id in range(10):
    print(f"\n=================== Run {run_id+1}/{10} =================")
    start_time = time.time()

    model = SpaMosaic(
        modBatch_dict=input_dict, input_key=input_key,
        batch_key='src', intra_knn=10, inter_knn=10, w_g=0.8, 
        seed=1234, 
        device='cuda:0'
    )

    model.train(net='wlgcn', lr=0.01, T=0.01, n_epochs=100)
    
    end_time = time.time()

    ad_embs = model.infer_emb(input_dict, emb_key='emb', final_latent_key='merged_emb')
    ad_mosaic = sc.concat(ad_embs)
    ad_mosaic = utls.get_umap(ad_mosaic, use_reps=['merged_emb'])


    # utls.plot_basis(ad_mosaic, basis='merged_emb_umap', color=['src'])

    utls.clustering(ad_mosaic, n_cluster=n_clusters, used_obsm='merged_emb', algo='mclust', key='mclust')
    utls.split_adata_ob(ad_embs, ad_mosaic, 'obs', 'mclust')

 
    # print(ad_mosaic)
    # print(ad_mosaic.obsm['merged_emb'])
    # print(ad_mosaic.obsm['merged_emb'].shape)  
    # print(ad_mosaic.obs['mclust'])
    # print(len(ad_mosaic.obs['mclust']))   


    os.makedirs(os.path.join(output_dir, 'latent'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'labels'), exist_ok=True)

    # Save latent features
    latent_features = ad_mosaic.obsm['merged_emb']
    np.save(os.path.join(output_dir, 'latent', f'latent_{run_id}.npy'), latent_features)

    # Save clustering results (using both mclust and KMeans for comparison)
    pre_label = ad_mosaic.obs['mclust']
    np.save(os.path.join(output_dir, 'labels', f'labels_mclust_{run_id}.npy'), pre_label)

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

