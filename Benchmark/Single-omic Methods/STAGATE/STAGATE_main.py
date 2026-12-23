import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import scanpy as sc
import matplotlib.pyplot as plt
import os
import sys

from sklearn.metrics.cluster import adjusted_rand_score

import STAGATE

# dataset_names = ["00_Human_lymph_node_slice1", "01_Human_lymph_node_slice2", "02_Human_tonsil_slice1", "03_Human_tonsil_slice2",
#                  "04_DBiT_seq", "05_MISAR_E15", "06_MISAR_E18", "07_Mouse_Breast_Tumor", "08_Human_Breast_Cancer", "09_Human_skin",
#                  "10_Mouse_Thymus1", "11_Mouse_postnatal_brain_Slice3", "12_Slide_tags", "13_Mouse_postnatal_brain_Slice1"]

dataset_name = "12_Slide_tags"

adata = sc.read_h5ad("/data/chenfuqun/01_working/04_spatial_multi-omics_review/01_spatial_multi_omics_methods/00_data/{}/adata_RNA.h5ad".format(dataset_name))
adata.var_names_make_unique()
print(adata)

#Normalization
sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=3000)
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)

STAGATE.Cal_Spatial_Net(adata, rad_cutoff=110)  # 调整阈值，使其大致在6左右  蛋白组2.0   染色质可及性组1.5  12数据集为110
STAGATE.Stats_Spatial_Net(adata)


import time as time

runtimes = []
for i in range(10):
    print("------------the {} is running-----------------------------".format(i))
    start_time = time.time()

    adata = STAGATE.train_STAGATE(adata, alpha=0)

    sc.pp.neighbors(adata, use_rep='STAGATE')
    sc.tl.umap(adata)

    end_time = time.time()
    runtime = end_time - start_time
    runtimes.append(runtime)

    result_path = "./stagate_mdedia_result/{}".format(dataset_name)
    os.makedirs(result_path, exist_ok=True)
    # adata.write_h5ad("./stagate_mdedia_result/{}/{}_{}.h5ad".format(dataset_name, dataset_name, i))


summary_data = pd.DataFrame({
    "run": list(range(10)),
    "runtime_seconds": runtimes
})


summary_data.to_csv(os.path.join(result_path, "log_summary.csv"), index=False)


## 调GraphST的mclust进行聚类分析

# import scanpy as sc
# import numpy as np
# import os

# def mclust_R(adata, num_cluster, modelNames='EEE', used_obsm='STAGATE', random_seed=2020):
#     """\
#     Clustering using the mclust algorithm.
#     The parameters are the same as those in the R package mclust.
#     """
#     import numpy as np

#     np.random.seed(random_seed)
#     import rpy2.robjects as robjects
#     robjects.r.library("mclust")

#     import rpy2.robjects.numpy2ri
#     rpy2.robjects.numpy2ri.activate()
#     r_random_seed = robjects.r['set.seed']
#     r_random_seed(random_seed)
#     rmclust = robjects.r['Mclust']

#     res = rmclust(rpy2.robjects.numpy2ri.numpy2rpy(adata.obsm[used_obsm]), num_cluster, modelNames)
#     mclust_res = np.array(res[-2])

#     adata.obs['mclust'] = mclust_res
#     adata.obs['mclust'] = adata.obs['mclust'].astype('int')
#     adata.obs['mclust'] = adata.obs['mclust'].astype('category')
#     return adata


# dataset_names = ["00_Human_lymph_node_slice1", "01_Human_lymph_node_slice2", "02_Human_tonsil_slice1", "03_Human_tonsil_slice2",
#                  "05_MISAR_E15", "06_MISAR_E18", "12_Slide_tags"]

# for dataset_name in dataset_names:

#     for i in range(10):
#         adata = sc.read_h5ad("./01_STAGATE/stagate_mdedia_result/{}/{}_{}.h5ad".format(dataset_name, dataset_name, i))
#         # print(adata)
#         output_dir = "results/{}".format(dataset_name)

#         if dataset_name in ["00_Human_lymph_node_slice1", "01_Human_lymph_node_slice2", "02_Human_tonsil_slice1", "03_Human_tonsil_slice2"]:
#             num_cluster = len(np.unique(adata.obs["final_annot"]))
#         elif dataset_name in ["05_MISAR_E15", "06_MISAR_E18"]:
#             num_cluster = len(np.unique(adata.obs["Combined_Clusters_annotation"]))
#         elif dataset_name in ["12_Slide_tags"]:
#             num_cluster = len(np.unique(adata.obs["cell_type"]))

#         adata = mclust_R(adata, used_obsm='STAGATE', num_cluster=num_cluster)
#         pre_label = adata.obs['mclust']
#         print(adata)

#         laten_z = adata.obs["mclust"]

#         os.makedirs(os.path.join(output_dir, 'latent'), exist_ok=True)
#         os.makedirs(os.path.join(output_dir, 'labels'), exist_ok=True)

#         # Save latent features
#         latent_features = laten_z
#         print(laten_z.shape)
#         np.save(os.path.join(output_dir, 'latent', f'latent_{i}.npy'), latent_features)

#         pre_label = pre_label
#         np.save(os.path.join(output_dir, 'labels', f'labels_{i}.npy'), pre_label)

#         result_path = "./results/{}".format(dataset_name)
#         os.makedirs(result_path, exist_ok=True)

#         np.save(r'./results/{}/{}_{}_pre_label.npy'.format(dataset_name, dataset_name, i), pre_label)
#         np.save(r'./results/{}/{}_{}_pre_label.npy'.format(dataset_name, dataset_name, i), laten_z)
#         adata.write_h5ad("./results/{}/{}_{}_new.h5ad".format(dataset_name, dataset_name, i))

#         print("======= Finish ==========")

