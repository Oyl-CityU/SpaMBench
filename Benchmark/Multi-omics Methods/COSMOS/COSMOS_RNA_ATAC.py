
import pandas as pd
import numpy as np
import scanpy as sc
import matplotlib
import matplotlib.pyplot as plt
from umap import UMAP
import sklearn
import seaborn as sns
# from COSMOS import cosmos
# from COSMOS.pyWNN import pyWNN 
import h5py
import warnings
warnings.filterwarnings('ignore')
random_seed = 20


import sys
sys.path.append('../') 
from COSMOS import cosmos
from COSMOS.pyWNN import pyWNN 
import torch
from os.path import join
import time
import os


# load data
data_dir = './00_data/13_Mouse_postnatal_brain_Slice1'
adata1 = sc.read_h5ad(join(data_dir, 'adata_RNA.h5ad'))
adata2 = sc.read_h5ad(join(data_dir, 'adata_ATAC.h5ad'))
adata1.var_names_make_unique()
adata2.var_names_make_unique()

print(adata1)
print(adata2)

output_dir = "results/13_Mouse_postnatal_brain_Slice1"

n_clusters = len(np.unique(adata1.obs['cell_type']))      
print("===========n_clusters:{}=========".format(n_clusters))    

adata1.X = adata1.X.astype('float64')  # dataset 11 需要这个操作
sc.pp.normalize_per_cell(adata1)
sc.pp.log1p(adata1)

sc.pp.log1p(adata2)

adata1.obs['x_pos'] = adata1.obsm['spatial'][:, 0]  
adata1.obs['y_pos'] = adata1.obsm['spatial'][:, 1] 

adata2.obs['x_pos'] = adata2.obsm['spatial'][:, 0]  
adata2.obs['y_pos'] = adata2.obsm['spatial'][:, 1] 


for run_id in range(10):
    # run_id = 8
    print(f"\n=================== Run {run_id+1}/{10} =================")
    # start_time = time.time()

    ## COSMOS training 
    cosmos_comb = cosmos.Cosmos(adata1=adata1,adata2=adata2)
    cosmos_comb.preprocessing_data(n_neighbors = 10)
    cosmos_comb.train(spatial_regularization_strength=0.01, z_dim=50, 
            lr=1e-3, wnn_epoch = 500, total_epoch=1000, max_patience_bef=10, max_patience_aft=30, min_stop=200, 
            random_seed=random_seed, gpu=0, regularization_acceleration=True, edge_subset_sz=1000000)
    weights = cosmos_comb.weights
    df_embedding = pd.DataFrame(cosmos_comb.embedding)

    # end_time = time.time()

    def screen_res(df_embedding, n_cluster = 5, res_s = 0.1, res_e = 1.0, step = 0.1):
        opt_res = res_s
        opt_clusters = n_cluster
        for res in np.arange(res_s,res_e,step):
            embedding_adata = sc.AnnData(df_embedding)
            sc.pp.neighbors(embedding_adata, n_neighbors=50, use_rep='X')
            # sc.tl.leiden(embedding_adata, resolution=float(res))
            sc.tl.leiden(embedding_adata, resolution=float(res))    # ATAC 数据使用的是louven进行聚类，默认分辨率是1
            clusters = list(embedding_adata.obs["leiden"])
            cluster_num = len(np.unique(clusters))
            print('res = ' + str(round(res, 2)) + ', Cluster# = ' + str(cluster_num))
            if cluster_num == n_cluster:
                opt_res = res
                opt_clusters = clusters
        print('optimal res = ' + str(round(opt_res, 2)))
        return opt_res, opt_clusters
    
    # Screening resolution that matches the given number of clusters 
    opt_res_cosmos, opt_clusters_cosmos = screen_res(df_embedding, res_s = 0.3, res_e = 0.5, step = 0.02, n_cluster = n_clusters)

#     os.makedirs(os.path.join(output_dir, 'latent'), exist_ok=True)
#     os.makedirs(os.path.join(output_dir, 'labels'), exist_ok=True)

#     # Save latent features
#     latent_features = df_embedding.values
#     np.save(os.path.join(output_dir, 'latent', f'latent_{run_id}.npy'), latent_features)

#     pre_label = np.array(opt_clusters_cosmos)
#     print("=====================cluster number: {}==============================".format(len(np.unique(pre_label))))
#     np.save(os.path.join(output_dir, 'labels', f'labels_mclust_{run_id}.npy'), pre_label)

#     # Record performance
#     log_data = {
#         "run_id": run_id,
#         "runtime_seconds": end_time - start_time
#     }
#     pd.DataFrame([log_data]).to_csv(os.path.join(output_dir, f"log_{run_id}.csv"), index=False)


# logs = []
# for run_id in range(10):
#     log_path = os.path.join(output_dir, f"log_{run_id}.csv")
#     if os.path.exists(log_path):
#         logs.append(pd.read_csv(log_path))
        
# if logs:
#     pd.concat(logs).to_csv(os.path.join(output_dir, "summary_log.csv"), index=False)

# print(f"\nAll experiments completed. Results saved to: {output_dir}")

