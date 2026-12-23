
import pandas as pd  
import numpy as np  
import scanpy as sc  
import anndata as ad  
import h5py  
import matplotlib.pyplot as plt  
from sklearn.metrics import adjusted_rand_score  
from sklearn.metrics.cluster import normalized_mutual_info_score as nmi  
# from SEPAR_model import SEPAR  

import sys
import os
# sys.path.append(os.path.abspath("./SEPAR-main"))

from SEPAR_model import SEPAR 
import time as time

# load data

data_file = "./00_data/13_Mouse_postnatal_brain_Slice1"
output_dir = "results/13_Mouse_postnatal_brain_Slice1"

data1 = sc.read_h5ad(os.path.join(data_file, "adata_RNA.h5ad"))
data2 = sc.read_h5ad(os.path.join(data_file, "adata_ATAC.h5ad"))
data1.var_names_make_unique()
data2.var_names_make_unique()
# data1.X = data1.X.toarray()
data2.X = data2.X.toarray()


adata_rna = data1
adata_atac = data2

# n_clusters = len(np.unique(data1.obs['Combined_Clusters_annotation']))   
# label= np.load("./00_data/07_Mouse_Breast_Tumor/labels.npy")
# n_clusters = len(np.unique(label))
n_clusters = 8
print("===========n_clusters:{}=========".format(n_clusters))    


# Normalize each modality  
sc.pp.normalize_total(adata_atac, target_sum=1e4)  
sc.pp.log1p(adata_atac)  
sc.pp.normalize_total(adata_rna, target_sum=1e4)  
sc.pp.log1p(adata_rna)  

# Combine modalities  
x_combined = np.concatenate((adata_atac.X, adata_rna.X), axis=1)  
var_combined = pd.concat([  
    adata_atac.var.assign(batch='ATAC'),  
    adata_rna.var.assign(batch='RNA')  
])  

# Create combined AnnData  
adata_combined = ad.AnnData(  
    X=x_combined,   
    obs=adata_atac.obs,   
    var=var_combined  
)  
# adata_combined.obsm['spatial'] = loc
adata_combined.obsm['spatial'] = adata_rna.obsm['spatial']

# Initialize SEPAR  
# n_cluster = len(np.unique(Y_atac))  
n_cluster = n_clusters
separ = SEPAR(adata_combined, n_cluster=n_cluster)  

# Preprocess without additional normalization  
separ.preprocess(min_cells=50, normalize=False)  
separ.compute_graph(radius_rate=1.3)  

# Feature selection  
separ.select_morani(nslt=5000)  

# Check modality distribution  
batch_counts = separ.adata.var['batch'].value_counts()  
print("Selected features per modality:", batch_counts)


for run_id in range(10):
    print(f"\n=================== Run {run_id+1}/{10} =================")
    start_time = time.time()

    # model train
    # Compute weights and run SEPAR  
    separ.compute_weight(n_cluster=n_cluster)  
    separ.separ_algorithm(  
        r=30,              # Number of patterns  
        alpha=0.5,         # Graph regularization  
        beta=0.01,         # Sparsity penalty (previously l1)  
        gamma=0.5,         # Pattern orthogonality (previously lam)  
        mean=False  
    )
 
    end_time = time.time()

    # Perform clustering  
    separ.clustering(n_cluster=n_clusters, N1=15, N2=1) 

    # laten
    # print(separ.Wpn)
    # print(separ.labelres)
    # print(separ.Wpn.shape)
    # print(separ.labelres.shape)

    os.makedirs(os.path.join(output_dir, 'latent'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'labels'), exist_ok=True)

    # Save latent features
    latent_features = separ.Wpn
    np.save(os.path.join(output_dir, 'latent', f'latent_{run_id}.npy'), latent_features)

    pre_label = separ.labelres
    print("=====================cluster number: {}==============================".format(len(np.unique(pre_label))))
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

