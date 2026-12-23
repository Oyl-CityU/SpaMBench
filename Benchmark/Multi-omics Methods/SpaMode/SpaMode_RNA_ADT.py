import os
import torch
import pandas as pd
import scanpy as sc
import numpy as np
import argparse
import scipy
import numpy as np
import matplotlib.pyplot as plt
import matplotlib

from SpaMode.utils import clustering
from SpaMode.preprocess import clr_normalize_each_cell, pca
from SpaMode.preprocess import fix_seed

import time

fix_seed(2024)

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

import json

with open("config/datasets.json", "r") as file:
    config = json.load(file)
    cfg = config["00"]


print('Loading Data...')
adata_omics_list = []
if cfg['RNA_Path'] != '':
    adata_omics1 = sc.read_h5ad(cfg['RNA_Path'])
    adata_omics1.var_names_make_unique()
    sc.pp.filter_genes(adata_omics1, min_cells=10)
    sc.pp.highly_variable_genes(adata_omics1, flavor="seurat_v3", n_top_genes=3000)
    sc.pp.normalize_total(adata_omics1, target_sum=1e4)
    sc.pp.log1p(adata_omics1)
    sc.pp.scale(adata_omics1)
    adata_omics1_high = adata_omics1[:, adata_omics1.var['highly_variable']]
    adata_omics1.obsm['feat'] = pca(adata_omics1_high, n_comps=30)
    adata_omics_list.append(adata_omics1)
    print('RNA Feat:')
    print(adata_omics1)
if cfg['ADT_Path'] != '':
    adata_omics2 = sc.read_h5ad(cfg['ADT_Path'])
    adata_omics2.var_names_make_unique()
    adata_omics2 = clr_normalize_each_cell(adata_omics2)
    sc.pp.scale(adata_omics2)
    adata_omics2.obsm['feat'] = pca(adata_omics2, n_comps=30)
    adata_omics_list.append(adata_omics2)
    print('ADT Feat:')
    print(adata_omics2)

from SpaMode.preprocess import construct_neighbor_graph_SpaMode
data = construct_neighbor_graph_SpaMode(adata_omics_list, datatype='10x',
                                        Spatial_neighbors=3, Feature_neighbors=20)

output_dir = "results/00_Human_lymph_node_slice1"

for run_id in range(10):
    print(f"\n=================== Run {run_id+1}/{10} =================")
    start_time = time.time()

    from SpaMode.Train import Train_SpaMode
    model = Train_SpaMode(data, datatype='10x', device=device, Arg=cfg)
    output = model.train()
    
    end_time = time.time()

    adata = adata_omics1.copy()
    adata.obsm['SpaMode'] = output['SpaMode'].copy()
    tool = 'mclust'  # mclust, leiden, and louvain
    n_clusters=cfg['n_clusters']
    print('n_clusters:', n_clusters)
    clustering(adata, key='SpaMode', add_key='SpaMode', n_clusters=n_clusters, method=tool, use_pca=True)
    label_list = adata.obs['SpaMode'].tolist()
    adata.obs['Our_label'] = np.array(label_list).astype(str)
    adata.obs['Our_label'] = adata.obs['Our_label'].astype('category')
    
    
    os.makedirs(os.path.join(output_dir, 'latent'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'labels'), exist_ok=True)

    # Save latent features
    latent_features = adata.obsm['SpaMode'] 
    np.save(os.path.join(output_dir, 'latent', f'latent_{run_id}.npy'), latent_features)

    # Save clustering results (using both mclust and KMeans for comparison)
    pre_label = adata.obs["SpaMode"].to_numpy()
    print("=====================cluster number：{}==============================".format(len(np.unique(pre_label))))
    np.save(os.path.join(output_dir, 'labels', f'labels_{run_id}.npy'), pre_label)

