
# This script illustrates the random seed sensitivity analysis using SpaMosaic as an example.
# The same experimental protocol was applied to the other methods, with method-specific adaptations.

import os
import scanpy as sc
from os.path import join

import sys
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, join(script_dir, '..', 'Benchmark', 'Multi-omics Methods', 'SpaMosaic'))

os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
from spamosaic import framework
from spamosaic.framework import SpaMosaic
import spamosaic.utils as utls
from spamosaic.preprocessing import RNA_preprocess, ADT_preprocess, Epigenome_preprocess

import time as time
import torch
import numpy as np
import pandas as pd


data_root = './00_data'
if not os.path.isdir(data_root):
    data_root = join(script_dir, '..', '..', '00_data')

seeds = [2020, 2022, 2025, 2028, 2030]
device = 'cuda:1'

for dataset, modality, n_clusters, knn in [
    ('00_Human_lymph_node_slice1', 'ADT', 10, 2),
    ('05_MISAR_E15', 'ATAC', 12, 10)
]:
    data_dir = join(data_root, dataset)

    for seed in seeds:
        # Initialize once per dataset and seed, before preprocessing.
        framework.set_seeds(seed)
        output_dir = join(script_dir, 'results_extra_seeds', dataset, f'seed_{seed}')

        ad1_rna = sc.read_h5ad(join(data_dir, 'adata_RNA.h5ad'))
        ad1_other = sc.read_h5ad(join(data_dir, f'adata_{modality}.h5ad'))
        ad1_other = ad1_other[ad1_rna.obs_names].copy()

        for adata in [ad1_rna, ad1_other]:
            adata.var_names_make_unique()
            adata.obs['src'] = 's1'

        input_dict = {
            'rna': [ad1_rna],
            modality.lower(): [ad1_other]
        }

        input_key = 'dimred_bc'
        if modality == 'ADT':
            RNA_preprocess(input_dict['rna'], batch_corr=True, favor='scanpy', n_hvg=5000, batch_key='src', key=input_key)
            ADT_preprocess(input_dict['adt'], batch_corr=True, batch_key='src', key=input_key)
        else:
            RNA_preprocess(input_dict['rna'], batch_corr=True, favor='adapted', n_hvg=5000, batch_key='src', key=input_key)
            Epigenome_preprocess(input_dict['atac'], batch_corr=True, n_peak=50000, batch_key='src', key=input_key)

        os.makedirs(join(output_dir, 'latent'), exist_ok=True)
        os.makedirs(join(output_dir, 'labels'), exist_ok=True)
        logs = []

        for run_id in range(10):
            print(f"\n=================== {dataset} Seed {seed} Run {run_id+1}/10 =================")
            start_time = time.time()

            # Prevent the constructor from restarting the same random sequence each run.
            original_seed = framework.set_seeds
            try:
                framework.set_seeds = lambda _: None
                model = SpaMosaic(
                    modBatch_dict=input_dict, input_key=input_key,
                    batch_key='src', intra_knn=knn, inter_knn=knn, w_g=0.8,
                    seed=seed, device=device
                )
            finally:
                framework.set_seeds = original_seed

            model.train(net='wlgcn', lr=0.01, T=0.01, n_epochs=100)

            with torch.no_grad():
                ad_embs = model.infer_emb(input_dict, emb_key='emb', final_latent_key='merged_emb')
            ad_mosaic = sc.concat(ad_embs)[ad1_rna.obs_names].copy()

            # Keep the clustering seed fixed without resetting the training RNG.
            state = np.random.get_state()
            try:
                utls.mclust_R(ad_mosaic, n_clusters, modelNames='EEE', used_obsm='merged_emb', random_seed=2020)
            finally:
                np.random.set_state(state)

            latent_features = ad_mosaic.obsm['merged_emb']
            pre_label = ad_mosaic.obs['mclust'].to_numpy(dtype=int)
            np.save(join(output_dir, 'latent', f'latent_{run_id}.npy'), latent_features)
            np.save(join(output_dir, 'labels', f'labels_{run_id}.npy'), pre_label)

            logs.append({
                'dataset': dataset,
                'seed': seed,
                'run_id': run_id,
                'runtime_seconds': time.time() - start_time
            })

        pd.DataFrame(logs).to_csv(join(output_dir, 'summary_log.csv'), index=False)
