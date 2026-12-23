import os
import torch
import pandas as pd
import scanpy as sc
import numpy as np

import SpatialGlue
import time as time

# Environment configuration. SpatialGlue pacakge can be implemented with either CPU or GPU. GPU acceleration is highly recommend for imporoved efficiency.
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

# the location of R, which is required for the 'mclust' algorithm. Please replace the path below with local R installation path
# os.environ['R_HOME'] = '/scbio4/tools/R/R-4.0.3_openblas/R-4.0.3'
os.environ['R_HOME'] = './00_software/anaconda/conda/envs/GraphST/lib/R'

# Specify data type
data_type = 'Spatial-epigenome-transcriptome'

# Fix random seed
from SpatialGlue.preprocess import fix_seed
random_seed = 2022
fix_seed(random_seed)


# read data
file_fold = './00_data/13_Mouse_postnatal_brain_Slice1/' #please replace 'file_fold' with the download path
adata_omics1 = sc.read_h5ad(file_fold + 'adata_RNA.h5ad')
adata_omics2 = sc.read_h5ad(file_fold + 'adata_ATAC.h5ad')

output_dir = "results/13_Mouse_postnatal_brain_Slice1_test_time"


# n_clusters = len(np.unique(adata_omics1.obs['Combined_Clusters_annotation']))   
n_clusters = 8
print("=========n_clusters:{}=============".format(n_clusters))     

adata_omics1.var_names_make_unique()
adata_omics2.var_names_make_unique()


from SpatialGlue.preprocess import clr_normalize_each_cell, pca, lsi

# RNA
sc.pp.filter_genes(adata_omics1, min_cells=10)
# sc.pp.filter_cells(adata_omics1, min_genes=200)

sc.pp.highly_variable_genes(adata_omics1, flavor="seurat_v3", n_top_genes=3000)
sc.pp.normalize_total(adata_omics1, target_sum=1e4)
sc.pp.log1p(adata_omics1)
sc.pp.scale(adata_omics1)

adata_omics1_high =  adata_omics1[:, adata_omics1.var['highly_variable']]
adata_omics1.obsm['feat'] = pca(adata_omics1_high, n_comps=50)

# ATAC
adata_omics2 = adata_omics2[adata_omics1.obs_names].copy() # .obsm['X_lsi'] represents the dimension reduced feature
if 'X_lsi' not in adata_omics2.obsm.keys():
    sc.pp.highly_variable_genes(adata_omics2, flavor="seurat_v3", n_top_genes=3000)
    lsi(adata_omics2, use_highly_variable=False, n_components=51)

adata_omics2.obsm['feat'] = adata_omics2.obsm['X_lsi'].copy()


from SpatialGlue.preprocess import clr_normalize_each_cell, pca

all_logs = []

from SpatialGlue.preprocess import construct_neighbor_graph
data = construct_neighbor_graph(adata_omics1, adata_omics2, datatype=data_type)

for run_id in range(10):
    print(f"\n=== Run {run_id+1}/{10} ===")
    start_time = time.time()
    
    # define model
    from SpatialGlue.SpatialGlue_pyG import Train_SpatialGlue
    model = Train_SpatialGlue(data, datatype=data_type, device=device)

    # train model
    output = model.train()
    
    end_time = time.time()

    adata = adata_omics1.copy()
    adata.obsm['emb_latent_omics1'] = output['emb_latent_omics1'].copy()
    adata.obsm['emb_latent_omics2'] = output['emb_latent_omics2'].copy()
    adata.obsm['SpatialGlue'] = output['SpatialGlue'].copy()
    adata.obsm['alpha'] = output['alpha']
    adata.obsm['alpha_omics1'] = output['alpha_omics1']
    adata.obsm['alpha_omics2'] = output['alpha_omics2']


    # we set 'mclust' as clustering tool by default. Users can also select 'leiden' and 'louvain'
    from SpatialGlue.utils import clustering
    tool = 'mclust' # mclust, leiden, and louvain
    clustering(adata, key='SpatialGlue', add_key='SpatialGlue', n_clusters=n_clusters, method=tool, use_pca=True)

    os.makedirs(os.path.join(output_dir, 'latent'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'labels'), exist_ok=True)

    # Save latent features
    latent_features = adata.obsm['SpatialGlue']
    np.save(os.path.join(output_dir, 'latent', f'latent_{run_id}.npy'), latent_features)

    # Save clustering results (using both mclust and KMeans for comparison)
    pre_label = adata.obs['mclust'] 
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
 
 
 