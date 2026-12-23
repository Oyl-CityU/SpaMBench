
import logging
import h5py
import numpy as np
import pandas as pd
import scanpy as sc
import warnings
from SMOPCA.utils import preprocess_adata
from SMOPCA.model import SMOPCA
from sklearn.cluster import KMeans
import os
import time as time

 
for handler in logging.root.handlers[:]:  # avoid DEBUG level information in jupyter notebook
    logging.root.removeHandler(handler)
logging.basicConfig(level=logging.INFO)  # use DEBUG for verbose information
warnings.filterwarnings('ignore')


data_path = "./00_data/10_Mouse_Thymus1"
adata1 = sc.read_h5ad(os.path.join(data_path, 'adata_RNA.h5ad'))
adata2 = sc.read_h5ad(os.path.join(data_path, 'adata_ADT.h5ad'))
adata1.var_names_make_unique()
adata2.var_names_make_unique()

output_dir = "results/10_Mouse_Thymus1"

# n_clusters = len(np.unique(adata1.obs['ground_truth']))   
# label= np.load("./00_data/07_Mouse_Breast_Tumor/labels.npy")
# n_clusters = len(np.unique(label))
n_clusters = 8
print("===========n_clusters:{}=========".format(n_clusters))    


top_3000_svgs_path = "./00_pp_datasets/SVGs_files/10_top3000_genes_pvalues.csv"
top_3000_svgs = pd.read_csv(top_3000_svgs_path, index_col=0)
top_genes = top_3000_svgs.index.tolist() 
adata1 = adata1[:, top_genes]
print(adata1)


X1, X2, pos = preprocess_adata([adata1, adata2])

print(X1.shape, X2.shape, pos.shape)


for run_id in range(10):
    print(f"\n=================== Run {run_id+1}/{10} =================")
    start_time = time.time()

    smopca = SMOPCA(Y_list=[X1.T, X2.T], Z_dim=20, pos=pos, intercept=False)
    smopca.estimateParams(sigma_init_list=(1, 1), tol_sigma=2e-5, sigma_xtol_list=(1e-6, 1e-6), gamma_init=5, estimate_gamma=True, gamma_tol=1)
    z = smopca.calculatePosterior()

    end_time = time.time()

    y_pred = KMeans(n_clusters=n_clusters, n_init=100).fit_predict(z)

    # adata_res = sc.AnnData(z)
    # adata_res.obsm['spatial'] = pos
    # adata_res.obs['pred'] = pd.Categorical(y_pred)
    # sc.pl.spatial(adata_res, color='pred', spot_size=100)

#     os.makedirs(os.path.join(output_dir, 'latent'), exist_ok=True)
#     os.makedirs(os.path.join(output_dir, 'labels'), exist_ok=True)

#     # Save latent features
#     latent_features = z
#     np.save(os.path.join(output_dir, 'latent', f'latent_{run_id}.npy'), latent_features)

#     # Save clustering results (using both mclust and KMeans for comparison)
#     pre_label = y_pred
#     print("=====================cluster number：{}==============================".format(len(np.unique(pre_label))))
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


