import numpy as np
import pandas as pd
import scanpy as sc

import matplotlib.pyplot as plt
import seaborn as sns

import os
from pathlib import Path
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

from scipy.sparse import csr_matrix
import SEDR

import time as time

import torch

random_seed = 2023
SEDR.fix_seed(random_seed)

# gpu
device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

# dataset_names = ["00_Human_lymph_node_slice1", "01_Human_lymph_node_slice2", "02_Human_tonsil_slice1", "03_Human_tonsil_slice2",
#                  "05_MISAR_E15", "06_MISAR_E18", "12_Slide_tags"]

dataset_names = ["12_Slide_tags"]

for dataset_name in dataset_names:
    adata = sc.read_h5ad("./00_data/{}/adata_RNA.h5ad".format(dataset_name))
    adata.var_names_make_unique()

    output_dir = "results/{}".format(dataset_name)

    if dataset_name in ["00_Human_lymph_node_slice1", "01_Human_lymph_node_slice2", "02_Human_tonsil_slice1", "03_Human_tonsil_slice2"]:
        num_cluster = len(np.unique(adata.obs["final_annot"]))
    elif dataset_name in ["05_MISAR_E15", "06_MISAR_E18"]:
        num_cluster = len(np.unique(adata.obs["Combined_Clusters_annotation"]))
    elif dataset_name in ["12_Slide_tags"]:
        num_cluster = len(np.unique(adata.obs["cell_type"]))

    n_clusters=num_cluster
    print("==== the number of clusters: {}===".format(n_clusters))     

    # adata.layers['count'] = adata.X.toarray()
    # sc.pp.filter_genes(adata, min_cells=50)
    sc.pp.filter_genes(adata, min_counts=10)
    sc.pp.normalize_total(adata, target_sum=1e6)
    sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=2000)
    adata = adata[:, adata.var['highly_variable'] == True]
    sc.pp.scale(adata)

    from sklearn.decomposition import PCA  # sklearn PCA is used because PCA in scanpy is not stable.
    adata_X = PCA(n_components=200, random_state=42).fit_transform(adata.X)     # PCA 的维度需要修改，跑蛋白数据的时候，直接修改到蛋白维度，默认是200
    adata.obsm['X_pca'] = adata_X

    graph_dict = SEDR.graph_construction(adata, 12)
    print(graph_dict)

    runtimes = []
    for i in range(10):
        start_time = time.time()
        print("----------------------the {} is running-----------------------------------".format(i))
        sedr_net = SEDR.Sedr(adata.obsm['X_pca'], graph_dict, mode='clustering', device=device)
        using_dec = True
        if using_dec:
            sedr_net.train_with_dec(N=1)
        else:
            sedr_net.train_without_dec(N=1)
        sedr_feat, _, _, _ = sedr_net.process()
        adata.obsm['SEDR'] = sedr_feat

        end_time = time.time()
        runtime = end_time - start_time
        runtimes.append(runtime)


        # import os
        # os.environ['R_HOME'] = '/data/chenfuqun/00_software/anaconda/conda/envs/SEDR/lib/R'

        # SEDR.mclust_R(adata, n_clusters, use_rep='SEDR', key_added='SEDR')

        # pre_label = adata.obs['SEDR']
        # laten_embedding = adata.obsm['SEDR']

        # os.makedirs(os.path.join(output_dir, 'latent'), exist_ok=True)
        # os.makedirs(os.path.join(output_dir, 'labels'), exist_ok=True)

        # # Save latent features
        # latent_features = laten_embedding
        # print(laten_embedding.shape)
        # np.save(os.path.join(output_dir, 'latent', f'latent_{i}.npy'), latent_features)

        # pre_label = pre_label
        # np.save(os.path.join(output_dir, 'labels', f'labels_{i}.npy'), pre_label)

        # adata.write_h5ad("./results/{}/{}_{}.h5ad".format(dataset_name, dataset_name, i))


    # print("======= Finish ==========")

    # summary_data = pd.DataFrame({
    #     "run": list(range(10)),
    #     "runtime_seconds": runtimes
    # })


    # summary_data.to_csv(os.path.join(output_dir, "log_summary.csv"), index=False)
