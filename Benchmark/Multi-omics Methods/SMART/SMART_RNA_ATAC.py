import os
import torch
import pandas as pd
import scanpy as sc
import warnings
from muon import prot as pt
from muon import atac as ac
from smart.train import train_SMART
from smart.utils import set_seed
from smart.utils import pca
from smart.utils import clustering
from smart.build_graph import Cal_Spatial_Net
from smart.MNN import Mutual_Nearest_Neighbors
import matplotlib.pyplot as plt
from sklearn.metrics import adjusted_rand_score

import numpy as np
import time

set_seed(2024)

# warnings.filterwarnings('ignore')
# Environment configuration. SMART pacakge can be implemented with either CPU or GPU. GPU acceleration is highly recommend for imporoved efficiency.
device = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')

# the location of R, which is required for the 'mclust' algorithm. Please replace the path below with local R installation path, use the command `R RHOME` to find the path.
os.environ['R_HOME'] = './00_software/anaconda/conda/envs/Smart_env/lib/R'


# read data
file_fold = './00_data/11_Mouse_postnatal_brain_Slice3/'  
output_dir = "results/11_Mouse_postnatal_brain_Slice3"

adata_omics1 = sc.read_h5ad(file_fold + 'adata_RNA.h5ad')
adata_omics2 = sc.read_h5ad(file_fold + 'adata_ATAC.h5ad')
adata_omics1.var_names_make_unique()
adata_omics2.var_names_make_unique()

# adata_omics1.obs["anno"]=pd.read_csv(file_fold+"anno.csv",index_col=0)["cluster"]
adata_omics1,adata_omics2

n_clusters = 8
print("===========n_clusters:{}=========".format(n_clusters))    


# RNA
sc.pp.filter_genes(adata_omics1, min_cells=10)

sc.pp.highly_variable_genes(adata_omics1, flavor="seurat_v3", n_top_genes=3000)
sc.pp.normalize_total(adata_omics1, target_sum=1e4)
sc.pp.log1p(adata_omics1)
sc.pp.scale(adata_omics1)

adata_omics1_high = adata_omics1[:, adata_omics1.var['highly_variable']]
adata_omics1.obsm['feat'] = pca(adata_omics1_high, n_comps=30)

# ATAC
adata_omics2 = adata_omics2[adata_omics1.obs_names].copy() 
ac.pp.tfidf(adata_omics2, scale_factor=1e4)
sc.pp.normalize_per_cell(adata_omics2, counts_per_cell_after=1e4)
sc.pp.log1p(adata_omics2)
adata_omics2.obsm['feat'] = pca(adata_omics2, n_comps=60)

Cal_Spatial_Net(adata_omics1, model="KNN", n_neighbors=4)
Cal_Spatial_Net(adata_omics2, model="KNN", n_neighbors=4)

adata_list=[adata_omics1,adata_omics2]
x = [torch.FloatTensor(adata.obsm["feat"]).to(device) for adata in adata_list]
edges =[torch.LongTensor(adata.uns["edgeList"]).to(device) for adata in adata_list ]
triplet_samples_list = [Mutual_Nearest_Neighbors(adata, key="feat", n_nearest_neighbors=3,farthest_ratio=0.6) for adata in adata_list]


for run_id in range(10):
    print(f"\n=================== Run {run_id+1}/{10} =================")
    start_time = time.time()

    model=train_SMART(features=x,
                edges=edges,
                triplet_samples_list=triplet_samples_list,
                weights=[1,1,1,1],
                emb_dim=64, 
                n_epochs=300,
                lr=1e-3,
                weight_decay=1e-5,
                device = device,
                window_size=10,
                slope=1e-4)

    adata_omics1.obsm["SMART"]=model(x, edges)[0].cpu().detach().numpy()

    end_time = time.time()

    tool = 'mclust'  # mclust, leiden, and louvain
    clustering(adata_omics1, key='SMART', add_key='SMART', n_clusters=n_clusters, method=tool, use_pca=True)
    # ari = adjusted_rand_score(adata_omics1.obs['anno'], adata_omics1.obs['SMART'])
    # print(ari)

    os.makedirs(os.path.join(output_dir, 'latent'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'labels'), exist_ok=True)

    # Save latent features
    latent_features = adata_omics1.obsm["SMART"]
    np.save(os.path.join(output_dir, 'latent', f'latent_{run_id}.npy'), latent_features)


    pre_label = adata_omics1.obs["SMART"].to_numpy()
    print("=====================cluster number: {}==============================".format(len(np.unique(pre_label))))
    np.save(os.path.join(output_dir, 'labels', f'labels_{run_id}.npy'), pre_label)

    # Record performance
    log_data = {
        "run_id": run_id,
        "runtime_seconds": end_time - start_time
    }
    pd.DataFrame([log_data]).to_csv(os.path.join(output_dir, f"log_{run_id}.csv"), index=False)

