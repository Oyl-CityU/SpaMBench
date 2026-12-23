import os

import scanpy as sc
import numpy as np
import time
import pandas as pd

from SpaMV.spamv import SpaMV
from SpaMV.utils import preprocess_dc, clustering


# Read data
file_fold = os.path.join(os.path.dirname(__file__), "./00_data/05_MISAR_E15")
n_clusters = 12

output_dir = os.path.join(os.path.dirname(__file__), "results/05_MISAR_E15")

adata_omics1 = sc.read_h5ad(os.path.join(file_fold, "adata_RNA.h5ad"))
adata_omics2 = sc.read_h5ad(os.path.join(file_fold, "adata_ATAC.h5ad"))
adata_omics1.var_names_make_unique()
adata_omics2.var_names_make_unique()

datasets = [adata_omics1, adata_omics2]
datasets = preprocess_dc(datasets, ["Transcriptome", "Epigenome"], scale=False)

for run_id in range(10):
    print(f"\n=================== Run {run_id+1}/{10} =================")
    start_time = time.time()
    
    model = SpaMV(datasets, interpretable=False)
    model.train()
    
    end_time = time.time()

    datasets[0].obsm["SpaMV"] = model.get_embedding()

    clustering(datasets[0], n_clusters=n_clusters, key="SpaMV")

    latent_features = datasets[0].obsm["SpaMV"]
    pre_label = datasets[0].obs["SpaMV"].to_numpy()

    os.makedirs(os.path.join(output_dir, "latent"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "labels"), exist_ok=True)

    latent_features = datasets[0].obsm["SpaMV"]
    np.save(os.path.join(output_dir, "latent", f"latent_{run_id}.npy"), latent_features)
        
    pre_label = datasets[0].obs["SpaMV"].to_numpy()
    np.save(os.path.join(output_dir, "labels", f"labels_{run_id}.npy"), pre_label)

    # Record performance
    log_data = {
        "run_id": run_id,
        "runtime_seconds": end_time - start_time
    }
    pd.DataFrame([log_data]).to_csv(os.path.join(output_dir, f"log_{run_id}.csv"), index=False)
    
    