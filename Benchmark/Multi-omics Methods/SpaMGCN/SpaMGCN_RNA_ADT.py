import os
import sys
sys.path.append('../MGCN-main')

from utils.misc import *
from train.train3 import Train,Test
# from datasets.data_utils import load_dataset
from model.Creat_model import creat_model
from utils.preprocess import *
from utils.utils import *

from torch.backends import cudnn
def fix_seed(seed):
    #seed = 2023
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.deterministic = True
    cudnn.benchmark = False
    
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'   


import networkx
import torch
import scipy.sparse as sp
import numpy as np
import os
import random
from munkres import Munkres
from sklearn import metrics
from sklearn.metrics import adjusted_rand_score as ari_score
from sklearn.metrics.cluster import normalized_mutual_info_score as nmi_score
from sklearn.decomposition import PCA
from torch.utils.data import Dataset
import argparse
import yaml
from torch_geometric.utils.convert import to_networkx
import pynvml
import time as time
import pandas as pd

def build_args():
    
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--dataset', type=str, default="acm")
    parser.add_argument('--seed', type=int, default=20)
    parser.add_argument('--cuda', type=bool, default=True)
    parser.add_argument('--n_input', type=int, default=None)
    parser.add_argument('--n_z', type=int, default=None)
    parser.add_argument('--freedom_degree', type=float, default=1.0)
    parser.add_argument('--epoch', type=int, default=None)
    parser.add_argument('--shuffle', type=bool, default=True)
    parser.add_argument('--sigma', type=float, default=None)
    parser.add_argument('--loss_n', type=float, default=None)
    parser.add_argument('--loss_w', type=float, default=None)
    parser.add_argument('--loss_s', type=float, default=None)
    parser.add_argument('--loss_a', type=float, default=None)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--acc', type=float, default=-1)
    parser.add_argument('--f1', type=float, default=-1)
    args = parser.parse_args([])
    return args


def pca(adata, use_reps=None, n_comps=10):
    
    """Dimension reduction with PCA algorithm"""
    
    from sklearn.decomposition import PCA
    from scipy.sparse.csc import csc_matrix
    from scipy.sparse.csr import csr_matrix
    pca = PCA(n_components=n_comps)
    if use_reps is not None:
       feat_pca = pca.fit_transform(adata.obsm[use_reps])
    else: 
       if isinstance(adata.X, csc_matrix) or isinstance(adata.X, csr_matrix):
          feat_pca = pca.fit_transform(adata.X.toarray()) 
       else:   
          feat_pca = pca.fit_transform(adata.X)
    
    return feat_pca

def clr_normalize_each_cell(adata, inplace=True):
    
    """Normalize count vector for each cell, i.e. for each row of .X"""

    import numpy as np
    import scipy

    def seurat_clr(x): 
        # TODO: support sparseness
        s = np.sum(np.log1p(x[x > 0]))
        exp = np.exp(s / len(x))
        return np.log1p(x / exp)

    if not inplace:
        adata = adata.copy()
    
    # apply to dense or sparse matrix, along axis. returns dense matrix
    adata.X = np.apply_along_axis(
        seurat_clr, 1, (adata.X.A if scipy.sparse.issparse(adata.X) else np.array(adata.X))
    )
    return adata     


args = build_args()
args = load_configs(args, "../MGCN-main/config/configs.yml")
# set_random_seed(2024)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# 淋巴结
import scanpy as sc
# adata_omics1 = sc.read_h5ad( '/home/hfzhang/data/空间转录组/Human_lymph_node/slice1/s1_adata_rna.h5ad')
# adata_omics2 = sc.read_h5ad('/home/hfzhang/data/空间转录组/Human_lymph_node/slice1/s1_adata_adt.h5ad')

data_file = "./00_data/00_Human_lymph_node_slice1"
output_dir = "results/00_Human_lymph_node_slice1"

import scanpy as sc
adata_omics1 = sc.read_h5ad(os.path.join(data_file, 'adata_RNA.h5ad'))
adata_omics2 = sc.read_h5ad(os.path.join(data_file, 'adata_ADT.h5ad'))

adata_omics1.var_names_make_unique()
adata_omics2.var_names_make_unique()
adata_omics1 = adata_omics1[adata_omics1.obs['final_annot'].notna()]  
adata_omics2 = adata_omics2[adata_omics2.obs['final_annot'].notna()] 


# RNA
sc.pp.filter_genes(adata_omics1, min_cells=10)
sc.pp.highly_variable_genes(adata_omics1, flavor="seurat_v3", n_top_genes=3000)
sc.pp.normalize_total(adata_omics1, target_sum=1e4)
sc.pp.log1p(adata_omics1)
sc.pp.scale(adata_omics1)

adata_omics1 =  adata_omics1[:, adata_omics1.var['highly_variable']]
adata_omics1.obsm['feat'] = pca(adata_omics1, n_comps=adata_omics2.n_vars-1)
# Protein
adata_omics2 = clr_normalize_each_cell(adata_omics2)
sc.pp.scale(adata_omics2)
adata_omics2.obsm['feat'] = pca(adata_omics2, n_comps=adata_omics2.n_vars-1)


def create_adj(adata):
    cell_position_omics1 = adata.obsm['spatial']
    adj_omics1 = construct_graph_by_coordinate(cell_position_omics1, n_neighbors=3)
    adata.uns['adj_spatial'] = adj_omics1
    adj_spatial_omics1 = adata.uns['adj_spatial']
    adj_spatial_omics1 = transform_adjacent_matrix(adj_spatial_omics1)
    adj_spatial_omics1 = adj_spatial_omics1.toarray()
    adj_spatial_omics1 = adj_spatial_omics1 + adj_spatial_omics1.T
    adj_spatial_omics1 = np.where(adj_spatial_omics1>1, 1, adj_spatial_omics1)
    adj = preprocess_graph(adj_spatial_omics1)
    return adj


label=adata_omics2.obs['final_annot'].values
classes, label = np.unique(label, return_inverse=True)
classes = classes.tolist()

args.n_input=adata_omics2.n_vars-1
args.n_input1=adata_omics2.n_vars-1
args.n_clusters=len(classes)
device='cuda:1'
args.n_clusters
random_seek=2024
args.Type='10x'

args.random_seed=random_seek
fix_seed(random_seek)

args.loss_n=0.001
args.epoch=300
args.tool='kmeans'
args.sigma=0.7

# adata_omics1_train, adata_omics2_train = adata_omics1, adata_omics1
# adata_omics2_train,adata_omics2_test =adata_omics2, adata_omics2
# label_train,label_test=label,label
args.n_clusters1=len(set(label))
args.n_clusters2=len(set(label))
adj_train=create_adj(adata_omics1)
# adj_test=create_adj(adata_omics1_test)
adj_train = adj_train.to(device)
# adj_test = adj_test.to(device)
features_omics1 = torch.FloatTensor(adata_omics1.obsm['feat'].copy()).to(device)
features_omics2 = torch.FloatTensor(adata_omics2.obsm['feat'].copy()).to(device)
# features_omics1_test = torch.FloatTensor(adata_omics1_test.obsm['feat'].copy()).to(device)
# features_omics2_test = torch.FloatTensor(adata_omics2_test.obsm['feat'].copy()).to(device)


os.makedirs(os.path.join(output_dir, 'latent'), exist_ok=True)
os.makedirs(os.path.join(output_dir, 'labels'), exist_ok=True)

all_latent = []
all_labels = []

for run_id in range(10):
    print(f"\n=================== Run {run_id+1}/10 =================")
    start_time = time.time()


    model = creat_model('spamgcn', args).to(device)
    model = Train(3000, model, adata_omics1, features_omics1, features_omics2, adj_train, label, device, args)
    end_time = time.time()

    # nmi, ari, ami, homogeneity, completeness, v_measure = Test(
    #     model, adata_omics1, features_omics1, features_omics2, adj_train, label, device, args, 'kmeans'
    # )
    # print(f"NMI: {nmi:.4f}, ARI: {ari:.4f}, AMI: {ami:.4f}, Homogeneity: {homogeneity:.4f}, Completeness: {completeness:.4f}, V-measure: {v_measure:.4f}")

    latent_features = adata_omics1.obsm['spaMGCN']  
    pre_label = adata_omics1.obs['spaMGCN'].values     

    np.save(os.path.join(output_dir, 'latent', f'latent_{run_id}.npy'), latent_features)
    np.save(os.path.join(output_dir, 'labels', f'labels_{run_id}.npy'), pre_label)


    all_latent.append(latent_features)
    all_labels.append(pre_label)


# logs = []
# for run_id in range(10):
#     log_path = os.path.join(output_dir, f"log_{run_id}.csv")
#     if os.path.exists(log_path):
#         logs.append(pd.read_csv(log_path))

# if logs:
#     pd.concat(logs).to_csv(os.path.join(output_dir, "summary_log.csv"), index=False)

# for i, latent in enumerate(all_latent):
#     adata_omics1.obsm[f'latent_{i}'] = latent

# for i, labels in enumerate(all_labels):
#     adata_omics1.obs[f'pred_{i}'] = labels.astype(str)  

# adata_omics1.write_h5ad(os.path.join(output_dir, 'adata_omics1_10runs.h5ad'))
# print(f"\nAll experiments completed. Integrated results saved to: {os.path.join(output_dir, 'adata_omics1_10runs.h5ad')}")

