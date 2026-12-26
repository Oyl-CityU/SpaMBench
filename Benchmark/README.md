# Benchmark scripts and dataset-specific parameter settings

## 1. Select the input data and set the target number of clusters

Before running a script, find the target dataset in the [benchmark dataset table](../datasets/DATASETS.md) and check the **Reference clusters** column. The input paths and annotation fields in each script correspond to the example dataset. If you change only the input path, the script may read the wrong annotation field or retain the cluster count from another dataset.

- Set the input directory to the folder containing the paired data files for the same tissue section (RNA and ADT, or RNA and ATAC). Verify that the cell or spot identifiers match and appear in the same order in both modalities.
- Set the target number of clusters (`K`) to the value in the **Reference clusters** column. If the script calculates `K` from annotations, verify the annotation field name and the number of distinct labels after filtering. For datasets without manually curated annotations, use the target cluster count specified in the table. This value serves only as a clustering target and should not be interpreted as the known number of biological cell types.
- Set a separate output directory for each dataset. Before running the script, check the compute device settings and the relative paths to the model code and configuration files.


## 2. Benchmark scripts and their corresponding reference tutorials

### CANDIES

| Modality combination | Representative script | Reference tutorial |
|---|---|---|
| RNA–ADT | `CANDIES_RNA_ADT.py` | `human-skin.ipynb` |
| RNA–ATAC | `CANDIES_RNA_ATAC.py` | `E18_mouse_brain.ipynb` |

#### Datasets and their corresponding reference tutorials

| Dataset | Reference tutorial | How the reference tutorial was applied |
|---|---|---|
| Human Lymph Node Slice1 | `human-skin.ipynb` | Applied the human skin RNA–ADT settings to lymph node slice 1 |
| Human Lymph Node Slice2 | `human-skin.ipynb` | Used the human skin RNA–ADT settings. The program raised an error when the training loss became NaN. |
| Human Tonsil Slice1 | `human-skin.ipynb` | Applied the human skin RNA–ADT settings to tonsil slice 1 |
| Human Tonsil Slice2 | `human-skin.ipynb` | Applied the human skin RNA–ADT settings to tonsil slice 2 |
| Mouse Embryonic Brain E15.5 | `E18_mouse_brain.ipynb` | Retained the E18.5 settings because both datasets were generated using MISAR-seq |
| Mouse Embryonic Brain E18.5 | `E18_mouse_brain.ipynb` | Matches the E18.5 mouse embryonic brain dataset in the tutorial |
| Human Melanoma | `E18_mouse_brain.ipynb` | Applied the embryonic brain RNA–ATAC settings to the Slide-tags data |
| Mouse Breast Tumor | `human-skin.ipynb` | Applied the human skin RNA–ADT settings to the SPOTS data |
| Mouse Embryo | `human-skin.ipynb` | Applied the human skin RNA–ADT settings to the DBiT data |
| Human Breast Cancer | `human-skin.ipynb` | Applied the human skin RNA–ADT settings to the Visium breast cancer data |
| Human Skin | `human-skin.ipynb` | Matches the human skin dataset in the tutorial |
| Mouse Thymus | `human-skin.ipynb` | Used the human skin RNA–ADT settings. The program raised an error when the training loss became NaN. |
| Mouse Postnatal Brain Slice1 | `E18_mouse_brain.ipynb` | Applied the embryonic brain RNA–ATAC settings to postnatal brain slice 1 |
| Mouse Postnatal Brain Slice2 | `E18_mouse_brain.ipynb` | Used the embryonic brain RNA–ATAC settings. The program ran out of memory during execution. |
| Human Renal ccRCC | `human-skin.ipynb` | Applied the human skin RNA–ADT settings to the Xenium data (insufficient GPU memory) |
| CosMx Human Breast Cancer | `human-skin.ipynb` | Applied the human skin RNA–ADT settings to the CosMx data (insufficient GPU memory) |

### COSMOS

| Modality combination | Representative script | Reference tutorial |
|---|---|---|
| RNA–ADT | `COSMOS_RNA_ADT.py` | `tutorial_DBiT_Seq_MouseEmbryo.ipynb` |
| RNA–ATAC | `COSMOS_RNA_ATAC.py` | `tutorial_ATAC_RNA_Seq_MouseBrain.ipynb` |

#### Datasets and their corresponding reference tutorials

| Dataset | Reference tutorial | How the reference tutorial was applied |
|---|---|---|
| Human Lymph Node Slice1 | `tutorial_DBiT_Seq_MouseEmbryo.ipynb` | Applied the DBiT-seq settings to human lymph node slice 1 |
| Human Lymph Node Slice2 | `tutorial_DBiT_Seq_MouseEmbryo.ipynb` | Applied the DBiT-seq settings to human lymph node slice 2 |
| Human Tonsil Slice1 | `tutorial_DBiT_Seq_MouseEmbryo.ipynb` | Applied the DBiT-seq settings to human tonsil slice 1 |
| Human Tonsil Slice2 | `tutorial_DBiT_Seq_MouseEmbryo.ipynb` | Applied the DBiT-seq settings to human tonsil slice 2 |
| Mouse Embryonic Brain E15.5 | `tutorial_ATAC_RNA_Seq_MouseBrain.ipynb` | Applied the mouse brain settings to the MISAR-seq E15.5 data and switched to Leiden clustering |
| Mouse Embryonic Brain E18.5 | `tutorial_ATAC_RNA_Seq_MouseBrain.ipynb` | Applied the mouse brain settings to the MISAR-seq E18.5 data and switched to Leiden clustering |
| Human Melanoma | `tutorial_ATAC_RNA_Seq_MouseBrain.ipynb` | Applied the mouse brain settings to the Slide-tags data and switched to Leiden clustering |
| Mouse Breast Tumor | `tutorial_DBiT_Seq_MouseEmbryo.ipynb` | Applied the DBiT-seq settings to the SPOTS data |
| Mouse Embryo | `tutorial_DBiT_Seq_MouseEmbryo.ipynb` | Matches the DBiT-seq mouse embryo dataset in the tutorial |
| Human Breast Cancer | `tutorial_DBiT_Seq_MouseEmbryo.ipynb` | Applied the DBiT-seq settings to the Visium breast cancer data |
| Human Skin | `tutorial_DBiT_Seq_MouseEmbryo.ipynb` | Applied the DBiT-seq settings to the Spatial CITE-seq data |
| Mouse Thymus | `tutorial_DBiT_Seq_MouseEmbryo.ipynb` | Applied the DBiT-seq settings to the Stereo CITE-seq data |
| Mouse Postnatal Brain Slice1 | `tutorial_ATAC_RNA_Seq_MouseBrain.ipynb` | Followed the training settings in the mouse brain tutorial and switched to Leiden clustering for slice 1 |
| Mouse Postnatal Brain Slice2 | `tutorial_ATAC_RNA_Seq_MouseBrain.ipynb` | Followed the training settings in the mouse brain tutorial and switched to Leiden clustering for slice 2 |
| Human Renal ccRCC | `tutorial_DBiT_Seq_MouseEmbryo.ipynb` | Applied the DBiT-seq training settings to the Xenium data |
| CosMx Human Breast Cancer | `tutorial_DBiT_Seq_MouseEmbryo.ipynb` | Applied the DBiT-seq training settings to the CosMx data |

### MISO

| Modality combination | Representative script | Reference tutorial |
|---|---|---|
| RNA–ADT | `MISO_RNA_ADT.py` | `tutorial.ipynb` |
| RNA–ATAC | `MISO_RNA_ATAC.py` | `tutorial.ipynb` |

#### Datasets and their corresponding reference tutorials

| Dataset | Reference tutorial | How the reference tutorial was applied |
|---|---|---|
| Human Lymph Node Slice1 | `tutorial.ipynb` | Retained the RNA and protein inputs from the tutorial and omitted image features |
| Human Lymph Node Slice2 | `tutorial.ipynb` | Retained the RNA and protein inputs from the tutorial and omitted image features |
| Human Tonsil Slice1 | `tutorial.ipynb` | Retained the RNA and protein inputs from the tutorial and omitted image features |
| Human Tonsil Slice2 | `tutorial.ipynb` | Retained the RNA and protein inputs from the tutorial and omitted image features |
| Mouse Embryonic Brain E15.5 | `tutorial.ipynb` | Replaced the protein input with ATAC data, applied ATAC-specific preprocessing, and omitted image features |
| Mouse Embryonic Brain E18.5 | `tutorial.ipynb` | Replaced the protein input with ATAC data, applied ATAC-specific preprocessing, and omitted image features |
| Human Melanoma | `tutorial.ipynb` | Replaced the protein input with ATAC data, applied ATAC-specific preprocessing, and omitted image features |
| Mouse Breast Tumor | `tutorial.ipynb` | Retained the RNA and protein inputs from the tutorial and omitted image features |
| Mouse Embryo | `tutorial.ipynb` | Retained the RNA and protein inputs from the tutorial and omitted image features |
| Human Breast Cancer | `tutorial.ipynb` | Retained the RNA and protein inputs from the tutorial and omitted image features |
| Human Skin | `tutorial.ipynb` | Retained the RNA and protein inputs from the tutorial and omitted image features |
| Mouse Thymus | `tutorial.ipynb` | Retained the RNA and protein inputs from the tutorial and omitted image features |
| Mouse Postnatal Brain Slice1 | `tutorial.ipynb` | Replaced the protein input with ATAC data, applied ATAC-specific preprocessing, and omitted image features |
| Mouse Postnatal Brain Slice2 | `tutorial.ipynb` | Replaced the protein input with ATAC data, applied ATAC-specific preprocessing, and omitted image features |
| Human Renal ccRCC | `tutorial.ipynb` | Retained the RNA and protein inputs from the tutorial and omitted image features |
| CosMx Human Breast Cancer | `tutorial.ipynb` | Retained the RNA and protein inputs from the tutorial and omitted image features |

### PRAGA

| Modality combination | Representative script | Reference tutorial |
|---|---|---|
| RNA–ADT | `PRAGA_RNA_ADT.py` | `run.sh` (HLN example) and `main.py` |
| RNA–ATAC | No separate script provided | `run.sh` (Mouse Brain example) and `main.py` |

The HLN and Mouse Brain examples set PRAGA’s two reconstruction loss weights (`RNA_weight` and `ADT_weight`) to `5/5` and `1/10`, respectively. The local benchmark used `1/1`. Reducing both weights from 5 to 1 preserved the ratio between the RNA and ADT reconstruction terms while reducing their weights relative to the other loss terms.

Adjusting the weights to `1/1` helped maintain stable training on some RNA–ADT datasets. With the `5/5` weights from the HLN example, the reconstruction loss became NaN on the sixth run for Human Lymph Node Slice1 and on the first run for both human tonsil slices and the mouse embryo dataset. In the original benchmark, all four datasets yielded results for 10 runs with `1/1`. Human Breast Cancer yielded NaN under both weight settings.
All five RNA–ATAC datasets also yielded NaN with both `1/10` and `1/1`, so they were excluded from the quantitative comparison for PRAGA.

| Dataset | Retest with example weights (RNA–ADT `5/5`, RNA–ATAC `1/10`) | Benchmark weights `1/1` |
|---|---|---|
| 00 · Human Lymph Node Slice1 | NaN on run 6 | Completed 10 runs in the original experiment |
| 02 · Human Tonsil Slice1 | NaN on run 1 | Completed 10 runs in the original experiment |
| 03 · Human Tonsil Slice2 | NaN on run 1 | Completed 10 runs in the original experiment |
| 04 · Mouse Embryo | NaN on run 1 | Completed 10 runs in the original experiment |
| 07 · Mouse Breast Tumor | NaN on run 3 | Completed 10 runs in the original experiment |
| 08 · Human Breast Cancer | NaN on run 1 | NaN on run 1 during retesting |
| All 5 RNA–ATAC datasets (05, 06, 11, 12, 13) | NaN on run 1 for all datasets | NaN on run 1 for all datasets during retesting |

#### Datasets and their corresponding reference tutorials

| Dataset | Reference tutorial | How the reference tutorial was applied |
|---|---|---|
| Human Lymph Node Slice1 | `run.sh` (HLN) | Followed the human lymph node example, with the local command changing the two reconstruction weights from 5/5 to 1/1 |
| Human Lymph Node Slice2 | `run.sh` (HLN) | Followed the human lymph node example, with the local command changing the two reconstruction weights from 5/5 to 1/1 |
| Human Tonsil Slice1 | `run.sh` (HLN) | Used the `10x` branch for human tonsil slice 1 |
| Human Tonsil Slice2 | `run.sh` (HLN) | Used the `10x` branch for human tonsil slice 2 |
| Mouse Embryonic Brain E15.5 | `run.sh` (Mouse Brain) | During retesting, the reconstruction loss became NaN with both `1/10` and `1/1` |
| Mouse Embryonic Brain E18.5 | `run.sh` (Mouse Brain) | During retesting, the reconstruction loss became NaN with both `1/10` and `1/1` |
| Human Melanoma | `run.sh` (Mouse Brain) | During retesting, the reconstruction loss became NaN with both `1/10` and `1/1` |
| Mouse Breast Tumor | `main.py` | Used the `SPOTS` branch |
| Mouse Embryo | `run.sh` (HLN) | Used the `10x` branch for the DBiT-seq data |
| Human Breast Cancer | `run.sh` (HLN) | Used the `10x` branch. The reconstruction loss became NaN with both `5/5` and `1/1`. |
| Human Skin | `run.sh` (HLN) | Used the `10x` branch for the human skin data |
| Mouse Thymus | `main.py` | Used the `Stereo-CITE-seq` branch |
| Mouse Postnatal Brain Slice1 | `run.sh` (Mouse Brain) | During retesting, the reconstruction loss became NaN with both `1/10` and `1/1` |
| Mouse Postnatal Brain Slice2 | `run.sh` (Mouse Brain) | During retesting, the reconstruction loss became NaN with both `1/10` and `1/1` |
| Human Renal ccRCC | `run.sh` (HLN) | Used the `10x` branch for the Xenium data |
| CosMx Human Breast Cancer | `run.sh` (HLN) | Used the `10x` branch for the CosMx data |

### PRESENT

| Modality combination | Representative script | Reference tutorial |
|---|---|---|
| RNA–ADT | `run_PRESENT_script.py` | `Tutorial3_spatial-RNA-ADT-data_representation_HumanLymphNode.ipynb` |
| RNA–ATAC | `run_PRESENT_script.py` | `Tutorial4_spatial-RNA-ATAC-data_representation_MouseBrain.ipynb` |

Both modality combinations used Leiden clustering. To align spatial domain maps across methods point by point at the original coordinates, both the local and public versions of `PRESENT/Main.py` changed `min_genes` for RNA and ADT and `min_features` for ATAC from 1 to 0. This prevented the removal of cells or spots with zero counts at this step.

#### Datasets and their corresponding reference tutorials

| Dataset | Reference tutorial | How the reference tutorial was applied |
|---|---|---|
| Human Lymph Node Slice1 | Tutorial 3 | Matches the human lymph node dataset in the tutorial |
| Human Lymph Node Slice2 | Tutorial 3 | Applied the human lymph node settings to slice 2 |
| Human Tonsil Slice1 | Tutorial 3 | Applied the human lymph node settings to tonsil slice 1 |
| Human Tonsil Slice2 | Tutorial 3 | Applied the human lymph node settings to tonsil slice 2 |
| Mouse Embryonic Brain E15.5 | Tutorial 4 | Retained the E18.5 settings because both datasets were generated using MISAR-seq |
| Mouse Embryonic Brain E18.5 | Tutorial 4 | Matches the E18.5 mouse embryonic brain dataset in the tutorial |
| Human Melanoma | Tutorial 4 | Applied the mouse embryonic brain settings to the Slide-tags data |
| Mouse Breast Tumor | Tutorial 3 | Applied the human lymph node settings to the SPOTS data |
| Mouse Embryo | Tutorial 3 | Applied the human lymph node settings to the DBiT data |
| Human Breast Cancer | Tutorial 3 | Applied the human lymph node settings to the Visium breast cancer data |
| Human Skin | Tutorial 3 | Applied the human lymph node settings to the Spatial CITE-seq data |
| Mouse Thymus | Tutorial 3 | Applied the human lymph node settings to the Stereo CITE-seq data |
| Mouse Postnatal Brain Slice1 | Tutorial 4 | Applied the embryonic brain settings to postnatal brain slice 1 |
| Mouse Postnatal Brain Slice2 | Tutorial 4 | Applied the embryonic brain settings to postnatal brain slice 2 |
| Human Renal ccRCC | Tutorial 3 | Applied the human lymph node settings to the Xenium data |
| CosMx Human Breast Cancer | Tutorial 3 | Applied the human lymph node settings to the CosMx data |

### SCIGMA

| Modality combination | Representative script | Reference tutorial |
|---|---|---|
| RNA–ADT | `SCIGMA_RNA_ADT.py` | Tutorial 2 (SPOTS) |
| RNA–ATAC | `SCIGMA_RNA_ATAC.py` | Tutorial 1 (Spatial ATAC-RNA-seq) |

To compare results across methods point by point at the original spatial coordinates, the benchmark retained all cells or spots and aligned the other modality to the original order of the RNA data.

#### Datasets and their corresponding reference tutorials

| Dataset | Reference tutorial | How the reference tutorial was applied |
|---|---|---|
| Human Lymph Node Slice1 | Tutorial 2 | Applied the SPOTS settings to lymph node slice 1 |
| Human Lymph Node Slice2 | Tutorial 2 | Applied the SPOTS settings to lymph node slice 2 |
| Human Tonsil Slice1 | Tutorial 2 | Applied the SPOTS settings to tonsil slice 1 |
| Human Tonsil Slice2 | Tutorial 2 | Applied the SPOTS settings to tonsil slice 2 |
| Mouse Embryonic Brain E15.5 | Tutorial 1 | Applied the spatial RNA–ATAC settings to the MISAR-seq E15.5 data |
| Mouse Embryonic Brain E18.5 | Tutorial 1 | Applied the spatial RNA–ATAC settings to the MISAR-seq E18.5 data |
| Human Melanoma | Tutorial 1 | Applied the spatial RNA–ATAC settings to the Slide-tags data |
| Mouse Breast Tumor | Tutorial 2 | Applied the mouse spleen settings to the breast tumor dataset because both datasets were generated using SPOTS |
| Mouse Embryo | Tutorial 2 | Applied the SPOTS settings to the DBiT data |
| Human Breast Cancer | Tutorial 2 | Applied the SPOTS settings to the Visium breast cancer data |
| Human Skin | Tutorial 2 | Applied the SPOTS settings to the Spatial CITE-seq data |
| Mouse Thymus | Tutorial 2 | Used the `Stereo-CITE-seq` preprocessing branch and retained the neighbor counts and training parameters from SPOTS |
| Mouse Postnatal Brain Slice1 | Tutorial 1 | Retained the Spatial ATAC-RNA-seq settings |
| Mouse Postnatal Brain Slice2 | Tutorial 1 | Retained the Spatial ATAC-RNA-seq settings |
| Human Renal ccRCC | Tutorial 2 | Applied the SPOTS settings to the Xenium data |
| CosMx Human Breast Cancer | Tutorial 2 | Applied the SPOTS settings to the CosMx data |

### SEPAR

| Modality combination | Representative script | Reference tutorial |
|---|---|---|
| RNA–ADT | `SEPAR_all_data_run_script.py` (replace the ATAC input with ADT) | `Tutorial4.ipynb` |
| RNA–ATAC | `SEPAR_all_data_run_script.py` | `Tutorial4.ipynb` |

#### Datasets and their corresponding reference tutorials

| Dataset | Reference tutorial | How the reference tutorial was applied |
|---|---|---|
| Human Lymph Node Slice1 | Tutorial 4 | Replaced ATAC with ADT and retained the tutorial’s two-modality analysis workflow |
| Human Lymph Node Slice2 | Tutorial 4 | Replaced ATAC with ADT and retained the tutorial’s two-modality analysis workflow |
| Human Tonsil Slice1 | Tutorial 4 | Replaced ATAC with ADT and retained the tutorial’s two-modality analysis workflow |
| Human Tonsil Slice2 | Tutorial 4 | Replaced ATAC with ADT and retained the tutorial’s two-modality analysis workflow |
| Mouse Embryonic Brain E15.5 | Tutorial 4 | Matches the MISAR-seq E15.5 mouse embryonic brain dataset in the tutorial |
| Mouse Embryonic Brain E18.5 | Tutorial 4 | Retained the E15.5 settings because both datasets were generated using MISAR-seq |
| Human Melanoma | Tutorial 4 | Applied the MISAR-seq RNA–ATAC workflow to the Slide-tags data |
| Mouse Breast Tumor | Tutorial 4 | Replaced ATAC with ADT and retained the tutorial’s two-modality analysis workflow |
| Mouse Embryo | Tutorial 4 | Replaced ATAC with ADT and retained the tutorial’s two-modality analysis workflow |
| Human Breast Cancer | Tutorial 4 | Replaced ATAC with ADT and retained the tutorial’s two-modality analysis workflow |
| Human Skin | Tutorial 4 | Replaced ATAC with ADT and retained the tutorial’s two-modality analysis workflow |
| Mouse Thymus | Tutorial 4 | Replaced ATAC with ADT and retained the tutorial’s two-modality analysis workflow |
| Mouse Postnatal Brain Slice1 | Tutorial 4 | Applied the embryonic brain RNA–ATAC workflow to postnatal brain slice 1 |
| Mouse Postnatal Brain Slice2 | Tutorial 4 | Applied the embryonic brain RNA–ATAC workflow to postnatal brain slice 2 |
| Human Renal ccRCC | Tutorial 4 | Replaced ATAC with ADT and retained the tutorial’s two-modality analysis workflow |
| CosMx Human Breast Cancer | Tutorial 4 | Replaced ATAC with ADT and retained the tutorial’s two-modality analysis workflow |

### SMART

| Modality combination | Representative script | Reference tutorial |
|---|---|---|
| RNA–ADT | `SMART_RNA_ADT.py` | Tutorial 2 (10x human lymph node) |
| RNA–ATAC | `SMART_RNA_ATAC.py` | Tutorial 3 (MISAR-seq mouse embryonic brain) |

#### Datasets and their corresponding reference tutorials

| Dataset | Reference tutorial | How the reference tutorial was applied |
|---|---|---|
| Human Lymph Node Slice1 | Tutorial 2 | Matches the 10x human lymph node dataset in the tutorial |
| Human Lymph Node Slice2 | Tutorial 2 | Applied the lymph node settings to slice 2 |
| Human Tonsil Slice1 | Tutorial 5 | Used the preprocessing and training parameters from Tutorial 5 and followed the single-slice training workflow in Tutorial 2 |
| Human Tonsil Slice2 | Tutorial 5 | Used the preprocessing and training parameters from Tutorial 5 and followed the single-slice training workflow in Tutorial 2 |
| Mouse Embryonic Brain E15.5 | Tutorial 3 | Retained the E18.5 settings because both datasets were generated using MISAR-seq |
| Mouse Embryonic Brain E18.5 | Tutorial 3 | Matches the MISAR-seq E18.5 mouse embryonic brain dataset in the tutorial |
| Human Melanoma | Tutorial 3 | Applied the MISAR-seq settings to the Slide-tags data |
| Mouse Breast Tumor | Tutorial 2 | Applied the lymph node settings to the SPOTS data |
| Mouse Embryo | Tutorial 2 | Retained the lymph node settings and set the number of ADT principal components to 22 to match the 22 protein features |
| Human Breast Cancer | Tutorial 2 | Applied the lymph node settings to the Visium breast cancer data |
| Human Skin | Tutorial 2 | Applied the lymph node settings to the Spatial CITE-seq data |
| Mouse Thymus | Tutorial 2 | Applied the lymph node settings to the Stereo CITE-seq data |
| Mouse Postnatal Brain Slice1 | Tutorial 3 | Applied the MISAR-seq settings to postnatal brain slice 1 |
| Mouse Postnatal Brain Slice2 | Tutorial 3 | Applied the MISAR-seq settings to postnatal brain slice 2 |
| Human Renal ccRCC | Tutorial 2 | Retained the lymph node settings and set the number of ADT principal components to 27 to match the 27 protein features |
| CosMx Human Breast Cancer | Tutorial 2 | Applied the lymph node settings to the CosMx data |

### SMMGCL

| Modality combination | Representative script | Reference tutorial |
|---|---|---|
| RNA–ADT | `SMMGCL_RNA_ADT.py` | `MSgenerate.py` (preprocessing) and `MS_train.py` (training) |
| RNA–ATAC | `SMMGCL_RNA_ATAC.py` | `MBgenerate.py` (preprocessing) and `MB_train.py` (training) |

#### Datasets and their corresponding reference tutorials

| Dataset | Reference tutorial | How the reference tutorial was applied |
|---|---|---|
| Human Lymph Node Slice1 | `MSgenerate.py`, `MS_train.py` | Applied the mouse spleen settings to human lymph node slice 1 |
| Human Lymph Node Slice2 | `MSgenerate.py`, `MS_train.py` | Applied the mouse spleen settings to human lymph node slice 2 |
| Human Tonsil Slice1 | `MSgenerate.py`, `MS_train.py` | Applied the mouse spleen settings to human tonsil slice 1 |
| Human Tonsil Slice2 | `MSgenerate.py`, `MS_train.py` | Applied the mouse spleen settings to human tonsil slice 2 |
| Mouse Embryonic Brain E15.5 | `MBgenerate.py`, `MB_train.py` | Applied the mouse brain settings to the MISAR-seq E15.5 data |
| Mouse Embryonic Brain E18.5 | `MBgenerate.py`, `MB_train.py` | Applied the mouse brain settings to the MISAR-seq E18.5 data |
| Human Melanoma | `MBgenerate.py`, `MB_train.py` | Applied the mouse brain settings to the Slide-tags melanoma data |
| Mouse Breast Tumor | `MSgenerate.py`, `MS_train.py` | Applied the mouse spleen settings to the SPOTS mouse breast tumor data |
| Mouse Embryo | `MSgenerate.py`, `MS_train.py` | Applied the mouse spleen settings to the DBiT mouse embryo data |
| Human Breast Cancer | `MSgenerate.py`, `MS_train.py` | Applied the mouse spleen settings to the Visium human breast cancer data |
| Human Skin | `MSgenerate.py`, `MS_train.py` | Applied the mouse spleen settings to the human skin data |
| Mouse Thymus | `MSgenerate.py`, `MS_train.py` | Applied the mouse spleen settings to the mouse thymus data |
| Mouse Postnatal Brain Slice1 | `MBgenerate.py`, `MB_train.py` | Applied the mouse brain settings to postnatal mouse brain slice 1 |
| Mouse Postnatal Brain Slice2 | `MBgenerate.py`, `MB_train.py` | Applied the mouse brain settings to postnatal mouse brain slice 2 |
| Human Renal ccRCC | `MSgenerate.py`, `MS_train.py` | Applied the mouse spleen settings to the Xenium clear cell renal cell carcinoma data |
| CosMx Human Breast Cancer | `MSgenerate.py`, `MS_train.py` | Applied the mouse spleen settings to the CosMx human breast cancer data |

### SMOPCA

| Modality combination | Representative script | Reference tutorial |
|---|---|---|
| RNA–ADT | `SMOPCA_stereo_seq_pipline.py` | `Tutorial-Stereo-CITE-seq.ipynb` |
| RNA–ADT (Human Skin) | `01_spatial_seq_pipline_code.py` (local experiment script) | `Tutorial-Spatial-CITE-seq.ipynb` |
| RNA–ATAC | No benchmark script provided | Instructions for preprocessing the gene activity matrix in the official `README.md` |

#### Datasets and their corresponding reference tutorials

| Dataset | Reference tutorial | How the reference tutorial was applied |
|---|---|---|
| Human Lymph Node Slice1 | Stereo-CITE-seq | Applied the mouse thymus settings to human lymph node slice 1 |
| Human Lymph Node Slice2 | Stereo-CITE-seq | Applied the mouse thymus settings to human lymph node slice 2 |
| Human Tonsil Slice1 | Stereo-CITE-seq | Applied the mouse thymus settings to human tonsil slice 1 |
| Human Tonsil Slice2 | Stereo-CITE-seq | Applied the mouse thymus settings to human tonsil slice 2 |
| Mouse Embryonic Brain E15.5 | Official `README.md` | Excluded from quantitative evaluation because no usable ATAC gene activity matrix was obtained |
| Mouse Embryonic Brain E18.5 | Official `README.md` | Excluded from quantitative evaluation because no usable ATAC gene activity matrix was obtained |
| Human Melanoma | Official `README.md` | Excluded from quantitative evaluation because no usable ATAC gene activity matrix was obtained |
| Mouse Breast Tumor | Stereo-CITE-seq | Applied the mouse thymus settings to the SPOTS data |
| Mouse Embryo | Stereo-CITE-seq | Applied the mouse thymus settings to the DBiT data |
| Human Breast Cancer | Stereo-CITE-seq | Applied the mouse thymus settings to the Visium breast cancer data |
| Human Skin | Spatial-CITE-seq | Applied the human tonsil settings to human skin because both datasets were generated using Spatial-CITE-seq |
| Mouse Thymus | Stereo-CITE-seq | Matches the Stereo-CITE-seq mouse thymus dataset in the tutorial |
| Mouse Postnatal Brain Slice1 | Official `README.md` | Excluded from quantitative evaluation because no usable ATAC gene activity matrix was obtained |
| Mouse Postnatal Brain Slice2 | Official `README.md` | Excluded from quantitative evaluation because no usable ATAC gene activity matrix was obtained |
| Human Renal ccRCC | Stereo-CITE-seq | Applied the mouse thymus settings to the Xenium data |
| CosMx Human Breast Cancer | Stereo-CITE-seq | Applied the mouse thymus settings to the CosMx data |

### spaMGCN

| Modality combination | Representative script | Reference tutorial |
|---|---|---|
| RNA–ADT | `SpaMGCN_RNA_ADT.py` | `test  S1.ipynb` |
| RNA–ATAC | `SpaMGCN_RNA_ATAC.py` | `test  MouseE15.ipynb` |

#### Datasets and their corresponding reference tutorials

| Dataset | Reference tutorial | How the reference tutorial was applied |
|---|---|---|
| Human Lymph Node Slice1 | `test  S1.ipynb` | Matches human lymph node slice 1 in the tutorial |
| Human Lymph Node Slice2 | `test  S2.ipynb` | Matches human lymph node slice 2 in the tutorial |
| Human Tonsil Slice1 | `test  S1.ipynb` | Retained the settings for lymph node slice 1 because both datasets were generated using Visium |
| Human Tonsil Slice2 | `test  S1.ipynb` | Retained the settings for lymph node slice 1 because both datasets were generated using Visium |
| Mouse Embryonic Brain E15.5 | `test  MouseE15.ipynb` | Matches the E15.5 mouse embryonic brain dataset in the tutorial |
| Mouse Embryonic Brain E18.5 | `test  MouseE15.ipynb` | Retained the E15.5 settings because both datasets were generated using MISAR-seq |
| Human Melanoma | `test  MouseE15.ipynb` | Adapted the two-modality settings from MouseE15 for melanoma |
| Mouse Breast Tumor | `test  spleen.ipynb` | Applied the mouse spleen settings to the breast tumor dataset because both datasets were generated using SPOTS |
| Mouse Embryo | `test  S1.ipynb` | Applied the S1 RNA–ADT settings to the DBiT data |
| Human Breast Cancer | `test  S1.ipynb` | Retained the settings for lymph node slice 1 because both datasets were generated using Visium |
| Human Skin | `test  S1.ipynb` | Applied the S1 RNA–ADT settings to the Spatial CITE-seq data |
| Mouse Thymus | `test  thymus.ipynb` | Matches the mouse thymus dataset in the tutorial |
| Mouse Postnatal Brain Slice1 | `test  MouseE15.ipynb` | Applied the embryonic brain RNA–ATAC settings to postnatal brain slice 1 |
| Mouse Postnatal Brain Slice2 | `test  MouseE15.ipynb` | Applied the embryonic brain RNA–ATAC settings to postnatal brain slice 2 |
| Human Renal ccRCC | `test  S1.ipynb` | Applied the S1 RNA–ADT settings to the Xenium data |
| CosMx Human Breast Cancer | `test  S1.ipynb` | Applied the S1 RNA–ADT settings to the CosMx data |

### SpaMICS

| Modality combination | Representative script | Reference tutorial |
|---|---|---|
| RNA–ADT | `SpaMICS_for_all_data.py` | `main.py` and `load_data.py` (RNA–ADT branch) |
| RNA–ATAC | `SpaMICS_for_all_data.py` | `main.py` and `load_data.py` (RNA–ATAC branch) |

#### Datasets and their corresponding reference tutorials

| Dataset | Reference tutorial | How the reference tutorial was applied |
|---|---|---|
| Human Lymph Node Slice1 | `main.py` (RNA–ADT) | Followed the human lymph node example using slice 1 |
| Human Lymph Node Slice2 | `main.py` (RNA–ADT) | Followed the human lymph node example using slice 2 |
| Human Tonsil Slice1 | `main.py` (RNA–ADT) | Followed the human tonsil example and analyzed slice 1 separately |
| Human Tonsil Slice2 | `main.py` (RNA–ADT) | Followed the human tonsil example and analyzed slice 2 separately |
| Mouse Embryonic Brain E15.5 | `main.py` (RNA–ATAC) | Followed the MISAR-seq E15.5 branch and retained the default loss weights in `opt.py` |
| Mouse Embryonic Brain E18.5 | `main.py` (RNA–ATAC) | Followed the MISAR-seq E18.5 branch and retained the default loss weights in `opt.py` |
| Human Melanoma | `main.py` (RNA–ATAC) | Used the Slide-tags data as in the human melanoma example |
| Mouse Breast Tumor | `main.py` (RNA–ADT) | Used the RNA–ADT workflow with the same loss weights as the human melanoma branch |
| Mouse Embryo | `main.py` (RNA–ADT) | Applied the default RNA–ADT settings to the DBiT data |
| Human Breast Cancer | `main.py` (RNA–ADT) | Matches the human breast cancer example |
| Human Skin | `main.py` (RNA–ADT) | Applied the RNA–ADT settings from the human breast cancer branch to the human skin data |
| Mouse Thymus | `main.py` (RNA–ADT) | Applied the RNA–ADT settings from the human breast cancer branch to the mouse thymus data |
| Mouse Postnatal Brain Slice1 | `main.py` (RNA–ATAC) | Applied the mouse brain RNA–ATAC settings to postnatal brain slice 1 |
| Mouse Postnatal Brain Slice2 | `main.py` (RNA–ATAC) | Applied the mouse brain RNA–ATAC settings to postnatal brain slice 2 |
| Human Renal ccRCC | `main.py` (RNA–ADT) | Applied the default RNA–ADT settings to the Xenium data |
| CosMx Human Breast Cancer | `main.py` (RNA–ADT) | Applied the default RNA–ADT settings to the CosMx data |

### SpaMode

| Modality combination | Representative script | Reference tutorial |
|---|---|---|
| RNA–ADT | `SpaMode_RNA_ADT.py` | `SpaMode_HLN_A1.ipynb` |
| RNA–ATAC | `SpaMode_RNA_ATAC.py` | `SpaMode_MISAR_E13.ipynb` |

#### Datasets and their corresponding reference tutorials

| Dataset | Reference tutorial | How the reference tutorial was applied |
|---|---|---|
| Human Lymph Node Slice1 | `SpaMode_HLN_A1.ipynb` | Matches the `HLN/A1` configuration |
| Human Lymph Node Slice2 | `SpaMode_HLN_A1.ipynb` | Matches the `HLN/D1` configuration |
| Human Tonsil Slice1 | `SpaMode_HLN_A1.ipynb` | Used the `HT/S1` configuration and analyzed slice 1 separately |
| Human Tonsil Slice2 | `SpaMode_HLN_A1.ipynb` | Used the `HT/S2` configuration and analyzed slice 2 separately |
| Mouse Embryonic Brain E15.5 | `SpaMode_MISAR_E13.ipynb` | Used the `MISAR/E15_5` configuration |
| Mouse Embryonic Brain E18.5 | `SpaMode_MISAR_E13.ipynb` | Used the `MISAR/E18_5` configuration |
| Human Melanoma | `SpaMode_MISAR_E13.ipynb` | Used the same training parameters as `MISAR/E15_5` |
| Mouse Breast Tumor | `SpaMode_HLN_A1.ipynb` | Retained the `HLN/A1` training parameters |
| Mouse Embryo | `SpaMode_HLN_A1.ipynb` | Retained the `HLN/A1` training parameters and reduced the protein data to 22 principal components |
| Human Breast Cancer | `SpaMode_HLN_A1.ipynb` | Retained the `HLN/A1` training parameters |
| Human Skin | `SpaMode_HLN_A1.ipynb` | Retained the `HLN/A1` training parameters |
| Mouse Thymus | `SpaMode_HLN_A1.ipynb` | Retained the `HLN/A1` training parameters |
| Mouse Postnatal Brain Slice1 | `SpaMode_MISAR_E13.ipynb` | Used the `Mouse_Brain/ATAC` configuration |
| Mouse Postnatal Brain Slice2 | `SpaMode_MISAR_E13.ipynb` | Used the `Mouse_Brain/ATAC` configuration |
| Human Renal ccRCC | `SpaMode_HLN_A1.ipynb` | Retained the RNA–ADT settings for Human Breast Cancer and reduced the protein data to 27 principal components |
| CosMx Human Breast Cancer | `SpaMode_HLN_A1.ipynb` | Retained the RNA–ADT settings for Human Breast Cancer |

### SpaMosaic

| Modality combination | Representative script | Reference tutorial |
|---|---|---|
| RNA–ADT | `SpaMosaic_RNA_ADT.py` | `Tonsil_vertical_beta.ipynb` |
| RNA–ATAC | `SpaMosaic_RNA_ATAC.py` | `MB_vertical_beta.ipynb` |

#### Datasets and their corresponding reference tutorials

| Dataset | Reference tutorial | How the reference tutorial was applied |
|---|---|---|
| Human Lymph Node Slice1 | `Tonsil_vertical_beta.ipynb` | Used the human tonsil single-slice settings for human lymph node slice 1 |
| Human Lymph Node Slice2 | `Tonsil_vertical_beta.ipynb` | Used the human tonsil single-slice settings for human lymph node slice 2 |
| Human Tonsil Slice1 | `Tonsil_vertical_beta.ipynb` | Followed the human tonsil vertical integration workflow and analyzed slice 1 separately |
| Human Tonsil Slice2 | `Tonsil_vertical_beta.ipynb` | Followed the human tonsil vertical integration workflow and analyzed slice 2 separately |
| Mouse Embryonic Brain E15.5 | `MB_vertical_beta.ipynb` | Used the mouse brain single-slice settings for the MISAR-seq E15.5 data |
| Mouse Embryonic Brain E18.5 | `MB_vertical_beta.ipynb` | Used the mouse brain single-slice settings for the MISAR-seq E18.5 data |
| Human Melanoma | `MB_vertical_beta.ipynb` | Used the mouse brain single-slice settings for the Slide-tags melanoma data |
| Mouse Breast Tumor | `Tonsil_vertical_beta.ipynb` | Used the human tonsil single-slice settings for the SPOTS mouse breast tumor data |
| Mouse Embryo | `Tonsil_vertical_beta.ipynb` | Used the human tonsil single-slice settings for the DBiT mouse embryo data |
| Human Breast Cancer | `Tonsil_vertical_beta.ipynb` | Used the human tonsil single-slice settings for the Visium human breast cancer data |
| Human Skin | `Tonsil_vertical_beta.ipynb` | Used the human tonsil single-slice settings for the human skin data |
| Mouse Thymus | `Tonsil_vertical_beta.ipynb` | Used the human tonsil single-slice settings for the mouse thymus data |
| Mouse Postnatal Brain Slice1 | `MB_vertical_beta.ipynb` | Used the mouse brain single-slice settings for postnatal mouse brain slice 1 |
| Mouse Postnatal Brain Slice2 | `MB_vertical_beta.ipynb` | Used the mouse brain single-slice settings for postnatal mouse brain slice 2 |
| Human Renal ccRCC | `Tonsil_vertical_beta.ipynb` | Used the human tonsil single-slice settings for the Xenium clear cell renal cell carcinoma data |
| CosMx Human Breast Cancer | `Tonsil_vertical_beta.ipynb` | Used the human tonsil single-slice settings for the CosMx human breast cancer data |

### SpaMultiVAE

| Modality combination | Representative script | Reference tutorial |
|---|---|---|
| RNA–ADT | `SpaMultiVAE_all_data.py` | `spaMultiVAE_tutorial.ipynb` |
| RNA–ATAC | `SpaMultiVAE_all_data.py` (switch the input and enable ATAC preprocessing) | `spaMultiVAE_tutorial.ipynb` |

#### Datasets and their corresponding reference tutorials

| Dataset | Reference tutorial | How the reference tutorial was applied |
|---|---|---|
| Human Lymph Node Slice1 | `spaMultiVAE_tutorial.ipynb` | Retained the joint RNA–ADT modeling workflow |
| Human Lymph Node Slice2 | `spaMultiVAE_tutorial.ipynb` | Retained the joint RNA–ADT modeling workflow |
| Human Tonsil Slice1 | `spaMultiVAE_tutorial.ipynb` | Followed the human tonsil example and analyzed slice 1 separately |
| Human Tonsil Slice2 | `spaMultiVAE_tutorial.ipynb` | Followed the human tonsil example and analyzed slice 2 separately |
| Mouse Embryonic Brain E15.5 | `spaMultiVAE_tutorial.ipynb` | Replaced the protein input in the tutorial with the preprocessed ATAC peak matrix |
| Mouse Embryonic Brain E18.5 | `spaMultiVAE_tutorial.ipynb` | Replaced the protein input in the tutorial with the preprocessed ATAC peak matrix |
| Human Melanoma | `spaMultiVAE_tutorial.ipynb` | Replaced the protein input in the tutorial with the preprocessed ATAC peak matrix |
| Mouse Breast Tumor | `spaMultiVAE_tutorial.ipynb` | Retained the joint RNA–ADT modeling workflow |
| Mouse Embryo | `spaMultiVAE_tutorial.ipynb` | Retained the joint RNA–ADT modeling workflow |
| Human Breast Cancer | `spaMultiVAE_tutorial.ipynb` | Retained the joint RNA–ADT modeling workflow |
| Human Skin | `spaMultiVAE_tutorial.ipynb` | Retained the joint RNA–ADT modeling workflow |
| Mouse Thymus | `spaMultiVAE_tutorial.ipynb` | Retained the joint RNA–ADT modeling workflow |
| Mouse Postnatal Brain Slice1 | `spaMultiVAE_tutorial.ipynb` | Replaced the protein input in the tutorial with the preprocessed ATAC peak matrix |
| Mouse Postnatal Brain Slice2 | `spaMultiVAE_tutorial.ipynb` | Replaced the protein input in the tutorial with the preprocessed ATAC peak matrix and set the batch size to 256 |
| Human Renal ccRCC | `spaMultiVAE_tutorial.ipynb` | Retained the joint RNA–ADT modeling workflow and set the batch size to 256 |
| CosMx Human Breast Cancer | `spaMultiVAE_tutorial.ipynb` | Retained the joint RNA–ADT modeling workflow and set the batch size to 256 |

### SpaMV

| Modality combination | Representative script | Reference tutorial |
|---|---|---|
| RNA–ADT | `SpaMV_RNA_ADT.py` | `Tutorial_realworld.ipynb` (`Mouse_Thymus` branch) |
| RNA–ATAC | `SpaMV_RNA_ATAC.py` | `Tutorial_realworld.ipynb` (`Mouse_Embryo` branch) |

Both modality combinations followed the tutorial’s spatial domain clustering workflow. To compare results across methods point by point at the original spatial coordinates, the benchmark retained all cells or spots and aligned the other modality to the original order of the RNA data.

#### Datasets and their corresponding reference tutorials

| Dataset | Reference tutorial | How the reference tutorial was applied |
|---|---|---|
| Human Lymph Node Slice1 | `Mouse_Thymus` | Applied the mouse thymus settings to human lymph node slice 1 |
| Human Lymph Node Slice2 | `Mouse_Thymus` | Applied the mouse thymus settings to human lymph node slice 2 |
| Human Tonsil Slice1 | `Mouse_Thymus` | Applied the mouse thymus settings to human tonsil slice 1 |
| Human Tonsil Slice2 | `Mouse_Thymus` | Applied the mouse thymus settings to human tonsil slice 2 |
| Mouse Embryonic Brain E15.5 | `Mouse_Embryo` | Applied the mouse embryo settings to the MISAR-seq E15.5 data |
| Mouse Embryonic Brain E18.5 | `Mouse_Embryo` | Applied the mouse embryo settings to the MISAR-seq E18.5 data |
| Human Melanoma | `Mouse_Embryo` | Applied the mouse embryo settings to the Slide-tags melanoma data |
| Mouse Breast Tumor | `Mouse_Thymus` | Applied the mouse thymus settings to the SPOTS mouse breast tumor data |
| Mouse Embryo | `Mouse_Thymus` | Selected the mouse thymus branch for the RNA–ADT modality combination |
| Human Breast Cancer | `Mouse_Thymus` | Applied the mouse thymus settings to the Visium human breast cancer data |
| Human Skin | `Mouse_Thymus` | Applied the mouse thymus settings to the human skin data |
| Mouse Thymus | `Mouse_Thymus` | Matches the mouse thymus dataset in the tutorial |
| Mouse Postnatal Brain Slice1 | `Mouse_Embryo` | Applied the mouse embryo settings to postnatal mouse brain slice 1 |
| Mouse Postnatal Brain Slice2 | `Mouse_Embryo` | Applied the mouse embryo settings to postnatal mouse brain slice 2 |
| Human Renal ccRCC | `Mouse_Thymus` | Selected the mouse thymus branch for the RNA–ADT modality combination |
| CosMx Human Breast Cancer | `Mouse_Thymus` | Applied the mouse thymus settings to the CosMx human breast cancer data |

### SpatialCOC

| Modality combination | Representative script | Reference tutorial |
|---|---|---|
| RNA–ADT | `SpatialCOC_RNA_ADT.py` | `Tutorial_5_Mouse_Thymus.ipynb` |
| RNA–ATAC | `SpatialCOC_RNA_ATAC.py` | `Tutorial_3_Mouse_Brain.ipynb` |

The RNA–ADT baseline experiments followed the training configuration and mclust clustering procedure in Tutorial 5. The RNA–ATAC baseline experiments followed the training configuration in Tutorial 3. The tutorial code uses mclust for clustering. We subsequently performed a Leiden resolution search on the learned latent embeddings to ensure consistency with the official workflow.

#### Datasets and their corresponding reference tutorials

| Dataset | Reference tutorial | How the reference tutorial was applied |
|---|---|---|
| Human Lymph Node Slice1 | Tutorial 5 (Mouse Thymus) | Applied the mouse thymus training settings to human lymph node slice 1 |
| Human Lymph Node Slice2 | Tutorial 5 (Mouse Thymus) | Applied the mouse thymus training settings to human lymph node slice 2 |
| Human Tonsil Slice1 | Tutorial 5 (Mouse Thymus) | Applied the mouse thymus training settings to human tonsil slice 1 |
| Human Tonsil Slice2 | Tutorial 5 (Mouse Thymus) | Applied the mouse thymus training settings to human tonsil slice 2 |
| Mouse Embryonic Brain E15.5 | Tutorial 3 (Mouse Brain) | Applied the mouse brain training settings to the MISAR-seq E15.5 data |
| Mouse Embryonic Brain E18.5 | Tutorial 3 (Mouse Brain) | Applied the mouse brain training settings to the MISAR-seq E18.5 data |
| Human Melanoma | Tutorial 3 (Mouse Brain) | Applied the mouse brain training settings to the Slide-tags melanoma data |
| Mouse Breast Tumor | Tutorial 5 (Mouse Thymus) | Applied the mouse thymus training settings to the SPOTS mouse breast tumor data |
| Mouse Embryo | Tutorial 5 (Mouse Thymus) | Applied the mouse thymus training settings to the DBiT mouse embryo data |
| Human Breast Cancer | Tutorial 5 (Mouse Thymus) | Applied the mouse thymus training settings to the Visium human breast cancer data |
| Human Skin | Tutorial 5 (Mouse Thymus) | Applied the mouse thymus training settings to the human skin data |
| Mouse Thymus | Tutorial 5 (Mouse Thymus) | Matches the mouse thymus dataset in the tutorial |
| Mouse Postnatal Brain Slice1 | Tutorial 3 (Mouse Brain) | Applied the mouse brain training settings to postnatal mouse brain slice 1 |
| Mouse Postnatal Brain Slice2 | Tutorial 3 (Mouse Brain) | Applied the mouse brain training settings to postnatal mouse brain slice 2 |
| Human Renal ccRCC | Tutorial 5 (Mouse Thymus) | Applied the mouse thymus training settings to the Xenium clear cell renal cell carcinoma data |
| CosMx Human Breast Cancer | Tutorial 5 (Mouse Thymus) | Applied the mouse thymus training settings to the CosMx human breast cancer data |

### SpatialGlue

| Modality combination | Representative script | Reference tutorial |
|---|---|---|
| RNA–ADT | `SpatialGlue_RNA_ADT.py` | Tutorial 1 (10x human lymph node) |
| RNA–ADT | `00_SpatialGlue_10X_pipline.ipynb` (local baseline experiments) | Tutorial 2 (Stereo-CITE-seq mouse thymus) and Tutorial 3 (SPOTS mouse spleen) |
| RNA–ATAC | `SpatialGlue_RNA_ATAC.py` | Tutorial 4 (Spatial-epigenome-transcriptome mouse brain) |

To compare results across methods point by point at the original spatial coordinates, the Stereo-CITE-seq and RNA–ATAC baseline experiments retained all cells or spots. All datasets used mclust for clustering.

#### Datasets and their corresponding reference tutorials

| Dataset | Reference tutorial | How the reference tutorial was applied |
|---|---|---|
| Human Lymph Node Slice1 | Tutorial 1 (10x) | Analyzed slice 1 using the tutorial’s 10x human lymph node settings |
| Human Lymph Node Slice2 | Tutorial 1 (10x) | Analyzed slice 2 using the tutorial’s 10x human lymph node settings |
| Human Tonsil Slice1 | Tutorial 1 (10x) | Applied the 10x human lymph node settings to human tonsil slice 1 |
| Human Tonsil Slice2 | Tutorial 1 (10x) | Applied the 10x human lymph node settings to human tonsil slice 2 |
| Mouse Embryonic Brain E15.5 | Tutorial 4 (Spatial-epigenome-transcriptome) | Applied the mouse brain RNA–ATAC settings to the MISAR-seq E15.5 data |
| Mouse Embryonic Brain E18.5 | Tutorial 4 (Spatial-epigenome-transcriptome) | Applied the mouse brain RNA–ATAC settings to the MISAR-seq E18.5 data |
| Human Melanoma | Tutorial 4 (Spatial-epigenome-transcriptome) | Applied the mouse brain RNA–ATAC settings to the Slide-tags melanoma data |
| Mouse Breast Tumor | Tutorial 3 (SPOTS) | Applied the SPOTS settings for mouse spleen to the mouse breast tumor data |
| Mouse Embryo | Tutorial 1 (10x) | Applied the 10x human lymph node settings to the DBiT mouse embryo data |
| Human Breast Cancer | Tutorial 1 (10x) | Applied the 10x human lymph node settings to the Visium human breast cancer data |
| Human Skin | Tutorial 1 (10x) | Applied the 10x human lymph node settings to the human skin data |
| Mouse Thymus | Tutorial 2 (Stereo-CITE-seq) | Matches the mouse thymus dataset in the tutorial |
| Mouse Postnatal Brain Slice1 | Tutorial 4 (Spatial-epigenome-transcriptome) | Applied the mouse brain RNA–ATAC settings to postnatal mouse brain slice 1 |
| Mouse Postnatal Brain Slice2 | Tutorial 4 (Spatial-epigenome-transcriptome) | Applied the mouse brain RNA–ATAC settings to postnatal mouse brain slice 2 |
| Human Renal ccRCC | Tutorial 1 (10x) | Applied the 10x human lymph node settings to the Xenium clear cell renal cell carcinoma data |
| CosMx Human Breast Cancer | Tutorial 1 (10x) | Applied the 10x human lymph node settings to the CosMx human breast cancer data |
