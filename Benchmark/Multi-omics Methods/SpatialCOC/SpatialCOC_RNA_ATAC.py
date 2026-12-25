import os
import sys
import tempfile
import time

import numpy as np
import scanpy as sc
import torch
from scipy.sparse import issparse
import pandas as pd

script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(script_dir))
from Model.INR import INRModel
from Model.model import DCCAE
from Model.preprocess import fix_seed, preprocessing

fix_seed(2024)

# Loading and preprocessing data
data_path = os.path.join(script_dir, "./00_data/12_Slide_tags")
adata_modality_1 = sc.read_h5ad(os.path.join(data_path, "adata_RNA.h5ad"))
adata_modality_2 = sc.read_h5ad(os.path.join(data_path, "adata_ATAC.h5ad"))
adata_modality_1.var_names_make_unique()
adata_modality_2.var_names_make_unique()

output_dir = "results/12_Slide_tags"

# n_clusters
# n_clusters = len(np.unique(adata_modality_1.obs['ground_truth']))   
n_clusters = 8
print("===========n_clusters:{}=========".format(n_clusters))    


adata_modality_1, adata_modality_2 = preprocessing(adata_modality_1, adata_modality_2, 'Spatial-epigenome-transcriptome')


## INR module training
def Spatially_Continuous_Reconstruction(adata, epoch_num):
    coords = adata.obsm['spatial'].astype(np.float32)
    node_feats = adata.X.astype(np.float32)

    coords = torch.from_numpy(coords).float()
    if issparse(node_feats):
        node_feats = node_feats.toarray()
    node_feats = torch.from_numpy(node_feats).float()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
    adata.uns['INR'] = reconstructed_X.detach().cpu().numpy()


# modality 1
Spatially_Continuous_Reconstruction(adata_modality_1, 1500)

# modality 2
Spatially_Continuous_Reconstruction(adata_modality_2, 200)

adata_modality_1.X = adata_modality_1.uns['INR']
adata_modality_2.obsm['X_pca'] = adata_modality_2.uns['INR']
sc.pp.pca(adata_modality_1)

for run_id in range(10):
    print(f"\n=================== Run {run_id+1}/{10} =================")
    start_time = time.time()

    # Train
    n_output = 30
    features1 = adata_modality_1.obsm['X_pca'].shape[1]  # Feature sizes
    features2 = adata_modality_2.obsm['X_pca'].shape[1]
    layers1 = [256, 256, n_output]  # nodes in each hidden layer and the output size
    layers2 = [256, 256, n_output]

    X = adata_modality_1.obsm['X_pca']
    Y = adata_modality_2.obsm['X_pca']

    use_rep = ['DCCAE_X', "DCCAE_Y", "DCCAE"]
    n_DCCA = 10
    epochs = 60
    model = DCCAE(input_size1=features1, input_size2=features2, n_components=n_DCCA, layer_sizes1=layers1, layer_sizes2=layers2, epoch_num=epochs)
    # DCCAE.fit writes checkpoint.model in the current directory.
    with tempfile.TemporaryDirectory() as tmp:
        previous_dir = os.getcwd()
        try:
            os.chdir(tmp)
            model.fit([X, Y])
        finally:
            os.chdir(previous_dir)
    Xs_transformed = model.transform([X, Y])
    adata_modality_1.obsm["DCCAE_X"] =  Xs_transformed[0]
    adata_modality_2.obsm["DCCAE_Y"] =  Xs_transformed[1]
    adata_modality_1.obsm["DCCAE"] = np.concatenate((adata_modality_1.obsm["DCCAE_X"], adata_modality_2.obsm["DCCAE_Y"]),axis=1)

    end_time = time.time()

    sc.pp.neighbors(adata_modality_1, use_rep=use_rep[2])
    # resolution should be adjusted to keep the suitable number of clusters
    sc.tl.leiden(adata_modality_1, key_added="clusters_leiden", resolution=0.7)



    os.makedirs(os.path.join(output_dir, 'latent'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'labels'), exist_ok=True)

    # Save latent features
    latent_features = adata_modality_1.obsm["DCCAE"]
    np.save(os.path.join(output_dir, 'latent', f'latent_{run_id}.npy'), latent_features)

    # Save clustering results (using both mclust and KMeans for comparison)
    pre_label = adata_modality_1.obs["clusters_mclust"]                      #Note: Although mclust is called here, the results are subsequently overwritten by Leiden resolution-based retrieval/search. The retrieval function is attached at the end of this script.
    print("=====================cluster number: {}==============================".format(len(np.unique(pre_label))))
    np.save(os.path.join(output_dir, 'labels', f'labels_{run_id}.npy'), pre_label)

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



# ========================================================== Leiden Processing==================================================================
# import scanpy as sc
# import numpy as np
# import os

# # =========================
# # Parameters
# # =========================
# n_clusters = 10
# res_s = 0.0
# res_e = 3.0
# step = 0.0005

# # SEEDS = [2020, 2022, 2025, 2028, 2030]

# latent_dir = "results_extra_spatial/12_Slide_tags/spatial_shuffle_100/latent"
# labels_dir = "results_extra_spatial/12_Slide_tags/spatial_shuffle_100/labels"

# os.makedirs(labels_dir, exist_ok=True)

# # =========================
# # Load AnnData
# # =========================
# adata = sc.read_h5ad(
#     "./00_data/12_Slide_tags/adata_RNA.h5ad"
# )

# # =========================
# # Search Leiden resolution
# # =========================
# def screen_res(adata, n_cluster, res_s=0.0, res_e=3.0, step=0.01):

#     for res in np.arange(res_s, res_e, step):

#         sc.tl.leiden(
#             adata,
#             resolution=float(res),
#             key_added="_temp_leiden",
#             random_state=2025
#         )

#         clusters = adata.obs["_temp_leiden"].copy()
#         cluster_num = clusters.nunique()

#         print(
#             f"resolution = {res:.2f}, "
#             f"Cluster# = {cluster_num}"
#         )

#         if cluster_num == n_cluster:
#             print(
#                 f">>> Found resolution = {res:.2f}, "
#                 f"Cluster# = {cluster_num}"
#             )

#             return res, clusters

#     raise ValueError(
#         f"Cannot find resolution producing exactly "
#         f"{n_cluster} clusters in [{res_s}, {res_e})."
#     )


# # =========================
# # Process 10 latent results
# # =========================
# for i in range(10):
    
#     # i=9
    
#     print("\n" + "=" * 60)
#     print(f"Processing latent_{i}")
#     print("=" * 60)

#     # 1. Load latent
#     latent_path = f"{latent_dir}/latent_{i}.npy"
#     latent = np.load(latent_path)

#     print(f"Loaded: {latent_path}")
#     print(f"Latent shape: {latent.shape}")

#     if latent.shape[0] != adata.n_obs:
#         raise ValueError(
#             f"latent_{i}: {latent.shape[0]} cells != "
#             f"{adata.n_obs} cells in AnnData"
#         )

#     # 2. Store latent
#     latent_key = f"SpatialCOC_latent_{i}"
#     adata.obsm[latent_key] = latent

#     # 3. Build KNN graph based on current latent
#     sc.pp.neighbors(
#         adata,
#         use_rep=latent_key
#     )

#     # 4. Search Leiden resolution
#     opt_res, opt_clusters = screen_res(
#         adata,
#         n_cluster=n_clusters,
#         res_s=res_s,
#         res_e=res_e,
#         step=step
#     )

#     # 5. Convert Leiden labels to numpy
#     labels = opt_clusters.astype(int).to_numpy()

#     # 6. Save labels
#     label_path = f"{labels_dir}/labels_{i}.npy"
#     np.save(label_path, labels)

#     print(f"\nlatent_{i}:")
#     print(f"Optimal resolution = {opt_res:.2f}")
#     print(f"Number of clusters = {len(np.unique(labels))}")

#     clusters, counts = np.unique(labels, return_counts=True)

#     for cluster, count in zip(clusters, counts):
#         print(f"Cluster {cluster}: {count} cells")

#     print(f"Saved to: {label_path}")


# # =========================
# # Finished
# # =========================
# print("\n" + "=" * 60)
# print("All 10 Leiden clustering results have been saved.")
# print("=" * 60)
