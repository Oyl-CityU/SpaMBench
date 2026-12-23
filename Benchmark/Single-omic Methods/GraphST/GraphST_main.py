import os
import torch
import pandas as pd
import scanpy as sc
from sklearn import metrics
import multiprocessing as mp
import numpy as np
import time as time

from GraphST import GraphST  # conda env create -f environment.yml

# Run device, by default, the package is implemented on 'cpu'. We recommend using GPU.
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

# the location of R, which is necessary for mclust algorithm. Please replace the path below with local R installation path
# os.environ['R_HOME'] = '/scbio4/tools/R/R-4.0.3_openblas/R-4.0.3'
os.environ['R_HOME'] = './00_software/anaconda/conda/envs/GraphST/lib/R'


# dataset_names = ["00_Human_lymph_node_slice1", "01_Human_lymph_node_slice2", "02_Human_tonsil_slice1", "03_Human_tonsil_slice2",
#                  "05_MISAR_E15", "06_MISAR_E18", "12_Slide_tags"]

dataset_names = ["12_Slide_tags"]

for dataset_name in dataset_names:

    # read data
    adata = sc.read_h5ad("./00_data/{}/adata_RNA.h5ad".format(dataset_name))
    adata.var_names_make_unique()

    if dataset_name in ["00_Human_lymph_node_slice1", "01_Human_lymph_node_slice2", "02_Human_tonsil_slice1", "03_Human_tonsil_slice2"]:
        num_cluster = len(np.unique(adata.obs["final_annot"]))
    elif dataset_name in ["05_MISAR_E15", "06_MISAR_E18"]:
        num_cluster = len(np.unique(adata.obs["Combined_Clusters_annotation"]))
    elif dataset_name in ["12_Slide_tags"]:
        num_cluster = len(np.unique(adata.obs["cell_type"]))

    n_clusters=num_cluster
    print(n_clusters)     

    output_dir = "results/{}".format(dataset_name)

    runtimes = []
    for i in range(10):
        print("===================the {} is running =================================".format(i))
        start_time = time.time()
        # define model
        model = GraphST.GraphST(adata, device=device)
        # train model
        adata = model.train()

        # set radius to specify the number of neighbors considered during refinement
        radius = 50
        tool = 'mclust' # mclust, leiden, and louvain

        end_time = time.time()
        runtime = end_time - start_time
        runtimes.append(runtime)

        # # clustering
        # from GraphST.utils import clustering

        # if tool == 'mclust':
        #     clustering(adata, n_clusters, radius=radius, method=tool, refinement=True) # For DLPFC dataset, we use optional refinement step.
        # elif tool in ['leiden', 'louvain']:
        #     clustering(adata, n_clusters, radius=radius, method=tool, start=0.1, end=2.0, increment=0.01, refinement=False)

        # pre_label = adata.obs['mclust']
        # laten_z = adata.obsm['emb']


        # os.makedirs(os.path.join(output_dir, 'latent'), exist_ok=True)
        # os.makedirs(os.path.join(output_dir, 'labels'), exist_ok=True)

        # # Save latent features
        # latent_features = laten_z
        # print(laten_z.shape)
        # np.save(os.path.join(output_dir, 'latent', f'latent_{i}.npy'), latent_features)

        # pre_label = pre_label
        # np.save(os.path.join(output_dir, 'labels', f'labels_{i}.npy'), pre_label)

        # adata.write_h5ad("./results/{}/{}_{}.h5ad".format(dataset_name, dataset_name, i))

    # summary_data = pd.DataFrame({
    #     "run": list(range(10)),
    #     "runtime_seconds": runtimes
    # })

    # summary_data.to_csv(os.path.join(output_dir, "log_summary.csv"), index=False)
    