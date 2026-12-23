
# fellow the Mouse thymus

import warnings
warnings.filterwarnings('ignore')
import torch
import anndata
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import csr_matrix

import os
os.environ['R_HOME'] = './00_software/anaconda/conda/envs/spatialCOC/lib/R'
os.environ['R_USER'] = './00_software/anaconda/conda/envs/spatialCOC/lib/python3.11/site-packages/rpy2'

import sys
sys.path.append(r'..')
from Model.INR import INRModel
from Model.utils import mclust_R, reorder_categories
from Model.model import DCCAE
from Model.preprocess import fix_seed, preprocessing
# fix_seed(2024)

import time as time


data_path = "./00_data/00_Human_lymph_node_slice1"
adata_modality_1 = sc.read_h5ad(os.path.join(data_path, "adata_RNA.h5ad"))
adata_modality_2 = sc.read_h5ad(os.path.join(data_path, "adata_ADT.h5ad"))
adata_modality_1.var_names_make_unique()
adata_modality_2.var_names_make_unique()

output_dir = "results/10_Mouse_Thymus1"

# n_clusters
# n_clusters = len(np.unique(adata_modality_1.obs['ground_truth']))   
n_clusters = 8
print("===========n_clusters:{}=========".format(n_clusters))    


fix_seed(2024)
adata_modality_1, adata_modality_2 = preprocessing(adata_modality_1, adata_modality_2, 'Stereo-CITE-seq')   # 'SPOTS'
adata_modality_1.uns["INR"] = adata_modality_1.X
adata_modality_2.uns["INR"] = adata_modality_2.X

adata_modality_1.X = adata_modality_1.uns['INR']
adata_modality_2.obsm['X_pca'] = adata_modality_2.uns['INR']
sc.pp.pca(adata_modality_1)

## INR module training
def Spatially_Continuous_Reconstruction(adata, epoch_num):
    coords = adata.obsm['spatial'].astype(np.float32)
    node_feats = adata.X.astype(np.float32)

    coords = torch.from_numpy(coords).float()
    if isinstance(node_feats, csr_matrix):
        node_feats = node_feats.toarray()
    node_feats = torch.from_numpy(node_feats).float()
    
    device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
    node_feats = node_feats.to(device)
    coords = coords.to(device)
    
    print(f'out_dim: {node_feats.shape[1]}')

    model = INRModel(
        X=node_feats,
        spatial_coord=coords,
        device=device,
        learning_rate=1e-4,
        reg_par=0,
        epoch_num=epoch_num,
        print_train_log_info=True
    )

    reconstructed_X = model.fit()
    if 'INR' not in adata.uns:
        adata.uns['INR'] = reconstructed_X

# modality 1
Spatially_Continuous_Reconstruction(adata_modality_1, 1500)

# modality 2
Spatially_Continuous_Reconstruction(adata_modality_2, 500)


for run_id in range(10):
    print(f"\n=================== Run {run_id+1}/{10} =================")
    start_time = time.time()

    # Train
    n_output = 19
    features1 = adata_modality_1.obsm['X_pca'].shape[1]  # Feature sizes
    features2 = adata_modality_2.obsm['X_pca'].shape[1]
    layers1 = [256, 256, n_output]  # nodes in each hidden layer and the output size
    layers2 = [256, 256, n_output]

    X = adata_modality_1.obsm['X_pca'].copy()
    Y = adata_modality_2.obsm['X_pca'].copy()

    use_rep = ['DCCAE_X', "DCCAE_Y", "DCCAE"]
    n_DCCAE = 8
    epochs = 150
    model = DCCAE(input_size1=features1, input_size2=features2, n_components=n_DCCAE, layer_sizes1=layers1, layer_sizes2=layers2, epoch_num=epochs)
    model.fit([X, Y])
    Xs_transformed = model.transform([X, Y])
    adata_modality_1.obsm["DCCAE_X"] =  Xs_transformed[0]
    adata_modality_2.obsm["DCCAE_Y"] =  Xs_transformed[1]
    adata_modality_1.obsm["DCCAE"] = np.concatenate((adata_modality_1.obsm["DCCAE_X"], adata_modality_2.obsm["DCCAE_Y"]),axis=1)

    end_time = time.time()

    use_rep = ['DCCAE_X', 'DCCAE_Y', 'DCCAE']
    mclust_R(adata_modality_1, used_obsm=use_rep[2], num_cluster=n_clusters)
    print(adata_modality_1)


#     os.makedirs(os.path.join(output_dir, 'latent'), exist_ok=True)
#     os.makedirs(os.path.join(output_dir, 'labels'), exist_ok=True)

#     # Save latent features
#     latent_features = adata_modality_1.obsm["DCCAE"]
#     np.save(os.path.join(output_dir, 'latent', f'latent_{run_id}.npy'), latent_features)

#     # Save clustering results (using both mclust and KMeans for comparison)
#     pre_label = adata_modality_1.obs["clusters_mclust"]
#     print("=====================cluster number: {}==============================".format(len(np.unique(pre_label))))
#     np.save(os.path.join(output_dir, 'labels', f'labels_{run_id}.npy'), pre_label)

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


# for i in range(10):
#     labels = np.load(os.path.join(output_dir, f'labels/labels_{i}.npy'), allow_pickle=True)
#     print(len(np.unique(labels)))



