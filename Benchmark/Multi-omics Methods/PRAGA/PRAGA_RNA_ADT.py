import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
import torch
import pandas as pd
import scanpy as sc
import numpy as np
import argparse
import time
from PRAGA.preprocess import fix_seed
from PRAGA.preprocess import clr_normalize_each_cell, pca
from PRAGA.preprocess import construct_neighbor_graph, lsi
from PRAGA.Train_model import Train
from PRAGA.Train_model_3M import Train_3M
from PRAGA.utils import clustering
import random
from torch.backends import cudnn



def fix_seed(seed):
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


def main(args):
    fix_seed(args.seed)

    # define device
    device = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')

    # read data
    if args.data_type in ['10x', 'SPOTS', 'Stereo-CITE-seq']:
        adata_omics1 = sc.read_h5ad(args.file_fold + 'adata_RNA.h5ad')
        adata_omics2 = sc.read_h5ad(args.file_fold + 'adata_ADT.h5ad')
    elif args.data_type == 'Spatial-epigenome-transcriptome':
        adata_omics1 = sc.read_h5ad(args.file_fold + 'adata_RNA.h5ad')
        adata_omics2 = sc.read_h5ad(args.file_fold + 'adata_ATAC.h5ad')
    elif args.data_type == 'Simulation':
        adata_omics1 = sc.read_h5ad(args.file_fold + 'adata_RNA.h5ad')
        adata_omics2 = sc.read_h5ad(args.file_fold + 'adata_ADT.h5ad')
        adata_omics3 = sc.read_h5ad(args.file_fold + 'adata_ATAC.h5ad')

    adata_omics1.var_names_make_unique()
    adata_omics2.var_names_make_unique()
    if args.data_type == 'Simulation':
        adata_omics3.var_names_make_unique()

    # Fix random seed
    random_seed = 2024
    fix_seed(random_seed)

    # Preprocess
    if args.data_type == '10x':
        # RNA
        sc.pp.filter_genes(adata_omics1, min_cells=10)
        sc.pp.highly_variable_genes(adata_omics1, flavor="seurat_v3", n_top_genes=3000)
        sc.pp.normalize_total(adata_omics1, target_sum=1e4)
        sc.pp.log1p(adata_omics1)
        sc.pp.scale(adata_omics1)
        adata_omics1_high = adata_omics1[:, adata_omics1.var['highly_variable']]
        adata_omics1.obsm['feat'] = pca(adata_omics1_high, n_comps=adata_omics2.n_vars - 1)
        # Protein
        adata_omics2 = clr_normalize_each_cell(adata_omics2)
        sc.pp.scale(adata_omics2)
        adata_omics2.obsm['feat'] = pca(adata_omics2, n_comps=adata_omics2.n_vars - 1)
        data = construct_neighbor_graph(adata_omics1, adata_omics2, datatype=args.data_type, Arg=args)
    elif args.data_type == 'Spatial-epigenome-transcriptome':
        # RNA
        sc.pp.filter_genes(adata_omics1, min_cells=10)
        # sc.pp.filter_cells(adata_omics1, min_genes=200)
        sc.pp.highly_variable_genes(adata_omics1, flavor="seurat_v3", n_top_genes=3000)
        sc.pp.normalize_total(adata_omics1, target_sum=1e4)
        sc.pp.log1p(adata_omics1)
        sc.pp.scale(adata_omics1)
        adata_omics1_high = adata_omics1[:, adata_omics1.var['highly_variable']]
        adata_omics1.obsm['feat'] = pca(adata_omics1_high, n_comps=50)
        # ATAC
        adata_omics2 = adata_omics2[
            adata_omics1.obs_names].copy()  # .obsm['X_lsi'] represents the dimension reduced feature
        if 'X_lsi' not in adata_omics2.obsm.keys():
            sc.pp.highly_variable_genes(adata_omics2, flavor="seurat_v3", n_top_genes=3000)
            lsi(adata_omics2, use_highly_variable=False, n_components=51)
        adata_omics2.obsm['feat'] = adata_omics2.obsm['X_lsi'].copy()
        data = construct_neighbor_graph(adata_omics1, adata_omics2, datatype=args.data_type, Arg=args)
    elif args.data_type == 'SPOTS':
        # RNA
        sc.pp.filter_genes(adata_omics1, min_cells=10)
        sc.pp.highly_variable_genes(adata_omics1, flavor="seurat_v3", n_top_genes=3000)
        sc.pp.normalize_total(adata_omics1, target_sum=1e4)
        sc.pp.log1p(adata_omics1)
        sc.pp.scale(adata_omics1)
        adata_omics1_high = adata_omics1[:, adata_omics1.var['highly_variable']]
        adata_omics1.obsm['feat'] = pca(adata_omics1_high, n_comps=adata_omics2.n_vars - 1)
        # Protein
        adata_omics2 = clr_normalize_each_cell(adata_omics2)
        sc.pp.scale(adata_omics2)
        adata_omics2.obsm['feat'] = pca(adata_omics2, n_comps=adata_omics2.n_vars - 1)
        data = construct_neighbor_graph(adata_omics1, adata_omics2, datatype=args.data_type, Arg=args)
    elif args.data_type == 'Stereo-CITE-seq':
        # RNA
        sc.pp.filter_genes(adata_omics1, min_cells=10)
        # sc.pp.filter_cells(adata_omics1, min_genes=80)
        sc.pp.filter_genes(adata_omics2, min_cells=50)
        adata_omics2 = adata_omics2[adata_omics1.obs_names].copy()
        sc.pp.highly_variable_genes(adata_omics1, flavor="seurat_v3", n_top_genes=3000)
        sc.pp.normalize_total(adata_omics1, target_sum=1e4)
        sc.pp.log1p(adata_omics1)
        adata_omics1_high = adata_omics1[:, adata_omics1.var['highly_variable']]
        adata_omics1.obsm['feat'] = pca(adata_omics1_high, n_comps=adata_omics2.n_vars - 1)
        # Protein
        adata_omics2 = clr_normalize_each_cell(adata_omics2)
        adata_omics2.obsm['feat'] = pca(adata_omics2, n_comps=adata_omics2.n_vars - 1)
        data = construct_neighbor_graph(adata_omics1, adata_omics2, datatype=args.data_type, Arg=args)
    elif args.data_type == 'Simulation':
        n_protein = adata_omics2.n_vars
        sc.pp.highly_variable_genes(adata_omics1, flavor="seurat_v3", n_top_genes=3000)
        sc.pp.normalize_total(adata_omics1, target_sum=1e4)
        sc.pp.log1p(adata_omics1)
        adata_omics1_high = adata_omics1[:, adata_omics1.var['highly_variable']]
        adata_omics1.obsm['feat'] = pca(adata_omics1_high, n_comps=n_protein)
        # Protein
        adata_omics2 = clr_normalize_each_cell(adata_omics2)
        adata_omics2.obsm['feat'] = pca(adata_omics2, n_comps=n_protein)
        # ATAC
        sc.pp.highly_variable_genes(adata_omics3, flavor="seurat_v3", n_top_genes=3000)
        lsi(adata_omics3, use_highly_variable=False, n_components=n_protein + 1)
        adata_omics3.obsm['feat'] = adata_omics3.obsm['X_lsi'].copy()

        from PRAGA.preprocess_3M import construct_neighbor_graph_3M
        data = construct_neighbor_graph_3M(adata_omics1, adata_omics2, adata_omics3)
    else:
        assert 0

    # define model
    if args.data_type == 'Simulation':
        model = Train_3M(data, datatype=args.data_type, device=device, Arg=args)
    else:
        model = Train(data, datatype=args.data_type, device=device, Arg=args)


    for run_id in range(10):
        # run_id = 3
        print(f"\n=================== Run {run_id+1}/{10} =================")

        start_time = time.time()

        # train model
        output = model.train()

        end_time = time.time()

        # torch.save(model.model.state_dict(), 'model_weights/PRAGA_' + args.data_type + '.pth')

        adata = adata_omics1.copy()
        adata.obsm['emb_latent_omics1'] = output['emb_latent_omics1'].copy()
        adata.obsm['emb_latent_omics2'] = output['emb_latent_omics2'].copy()
        adata.obsm['PRAGA'] = output['PRAGA'].copy()

        nan_check = np.any(np.isnan(adata.obsm['PRAGA']))
        nan_positions = np.where(np.isnan(adata.obsm['PRAGA']))
        print(f"Total NaN values: {nan_check}")
        print(f"NaN values found at positions: {nan_positions}")

        # Clustering
        tool = 'mclust' # mclust, leiden, and louvain
        clustering(adata, key='PRAGA', add_key='PRAGA', n_clusters=args.n_clusters, method=tool, use_pca=True)

        label = adata.obs['PRAGA']
        print(label)
        laten = adata.obsm['PRAGA']
        print(laten.shape)

        # if args.data_type == 'Simulation':
        #     ids = label.index.astype(str).str[:4]
        #     int_list = [int(num_str) for num_str in ids]
        #     list = [-1 for i in range(len(int_list))]
        #     for i in range(len(int_list)):
        #         list[int_list[i]] = label[i]
        #     spot_size = 60
        # else:
        #     list = label.tolist()
        #     spot_size = 20

        # # Save results
        # output_file = args.txt_out_path
        # with open(output_file, 'w') as f:
        #     for num in list:
        #         f.write(f"{num}\n")

        # # visualization

        # if args.data_type == 'Stereo-CITE-seq':
        #     adata.obsm['spatial'][:, 1] = -1 * adata.obsm['spatial'][:, 1]
        # elif args.data_type == 'SPOTS':
        #     # flip tissue image
        #     import numpy as np
        #     adata.obsm['spatial'] = np.rot90(np.rot90(np.rot90(np.array(adata.obsm['spatial'])).T).T).T
        #     adata.obsm['spatial'][:, 1] = -1 * adata.obsm['spatial'][:, 1]

        # import matplotlib.pyplot as plt
        # fig, ax_list = plt.subplots(1, 2, figsize=(7, 3))
        # sc.pp.neighbors(adata, use_rep='PRAGA', n_neighbors=500)
        # sc.tl.umap(adata)

        # sc.pl.umap(adata, color='PRAGA', ax=ax_list[0], title='PRAGA', s=spot_size, show=False)
        # sc.pl.embedding(adata, basis='spatial', color='PRAGA', ax=ax_list[1], title='PRAGA', s=spot_size, show=False)

        # plt.tight_layout(w_pad=0.3)
        # plt.savefig(args.vis_out_path)

   
    #     os.makedirs(os.path.join(args.output_dir, 'latent'), exist_ok=True)
    #     os.makedirs(os.path.join(args.output_dir, 'labels'), exist_ok=True)

    #     # Save latent features
    #     latent_features = laten
    #     np.save(os.path.join(args.output_dir, 'latent', f'latent_{run_id}.npy'), latent_features)

    #     # Save clustering results (using both mclust and KMeans for comparison)
    #     pre_label = label
    #     print("=====================cluster number：{}==============================".format(len(np.unique(pre_label))))
    #     np.save(os.path.join(args.output_dir, 'labels', f'labels_{run_id}.npy'), pre_label)

    #     # Record performance
    #     log_data = {
    #         "run_id": run_id,
    #         "runtime_seconds": end_time - start_time
    #     }
    #     pd.DataFrame([log_data]).to_csv(os.path.join(args.output_dir, f"log_{run_id}.csv"), index=False)


    # logs = []
    # for run_id in range(10):
    #     log_path = os.path.join(args.output_dir, f"log_{run_id}.csv")
    #     if os.path.exists(log_path):
    #         logs.append(pd.read_csv(log_path))
            
    # if logs:
    #     pd.concat(logs).to_csv(os.path.join(args.output_dir, "summary_log.csv"), index=False)

    # print(f"\nAll experiments completed. Results saved to: {args.output_dir}")


    # for i in range(10):
    #     labels = np.load(os.path.join(args.output_dir, f'labels/labels_{i}.npy'), allow_pickle=True)
    #     print(len(np.unique(labels)))





if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Script to modify global variable')
    parser.add_argument('--file_fold', type=str,
                        help='Path to data folder')
    parser.add_argument('--data_type', type=str,
                        choices=['10x', 'Spatial-epigenome-transcriptome', 'SPOTS', 'Stereo-CITE-seq', 'Simulation'],
                        help='data_type')
    parser.add_argument('--n_clusters', type=int,
                        help='n_clusters for clustering')

    parser.add_argument('--init_k', type=int, default=10, help='init k')
    parser.add_argument('--KNN_k', type=int, default=20, help='KNN_k')
    parser.add_argument('--alpha', type=float, default=0.9, help='init k')
    parser.add_argument('--cl_weight', type=float, default=1, help='weight')
    parser.add_argument('--RNA_weight', type=float, default=5, help='weight')
    parser.add_argument('--ADT_weight', type=float, default=5, help='weight')
    parser.add_argument('--tau', type=float, default=2, help='temperature')
    parser.add_argument('--seed', default=2024, type=int, help='seed')
    parser.add_argument('--vis_out_path', type=str, default='results/HLN.png', help='vis_out_path')
    parser.add_argument('--txt_out_path', type=str, default='results/HLN.txt', help='txt_out_path')
    parser.add_argument("--output_dir", type=str)
    args = parser.parse_args()
    main(args)
