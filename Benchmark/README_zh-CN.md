# 基准测试脚本与各数据集的参数设置

## 1. 选择输入数据并确定目标聚类簇数

运行脚本前，请在[基准测试数据集表](../datasets/DATASETS.md)中找到目标数据集，查看 **Reference clusters** 列。脚本中的输入路径和注释字段与示例数据集对应。如果只修改输入路径，脚本可能会读取错误的注释字段，或沿用其他数据集的聚类簇数。

- 将输入目录设为同一组织切片的配对数据文件所在目录（RNA 与 ADT，或 RNA 与 ATAC）。请核对两种模态的细胞或空间点（spot）标识符及其排列顺序是否一致。
- 将目标聚类簇数（`K`）设为 **Reference clusters** 列中的值。如果脚本根据注释计算 `K`，请核对注释字段名和过滤后不同标签的数量。对于缺少人工整理注释的数据集，直接使用表中指定的目标簇数。该值仅用于设定聚类目标，不能视为已知的生物学细胞类型数量。
- 为每个数据集单独设置输出目录。运行前，请检查计算设备设置，以及模型代码和配置文件的相对路径。


## 2. 基准测试脚本与参考教程的对应关系

### CANDIES

| 模态组合 | 代表性脚本 | 参考教程 |
|---|---|---|
| RNA–ADT | `CANDIES_RNA_ADT.py` | `human-skin.ipynb` |
| RNA–ATAC | `CANDIES_RNA_ATAC.py` | `E18_mouse_brain.ipynb` |

#### 各数据集与参考教程的对应关系

| 数据集 | 参考教程 | 与参考教程的对应关系 |
|---|---|---|
| Human Lymph Node Slice1 | `human-skin.ipynb` | 将人皮肤的 RNA–ADT 配置用于淋巴结切片 1 |
| Human Lymph Node Slice2 | `human-skin.ipynb` | 参考人皮肤的 RNA–ADT 配置（训练时损失值为 NaN，程序报错） |
| Human Tonsil Slice1 | `human-skin.ipynb` | 将人皮肤的 RNA–ADT 配置用于扁桃体切片 1 |
| Human Tonsil Slice2 | `human-skin.ipynb` | 将人皮肤的 RNA–ADT 配置用于扁桃体切片 2 |
| Mouse Embryonic Brain E15.5 | `E18_mouse_brain.ipynb` | 同为 MISAR-seq 数据，沿用 E18.5 的配置 |
| Mouse Embryonic Brain E18.5 | `E18_mouse_brain.ipynb` | 对应教程中的 E18.5 小鼠胚胎脑 |
| Human Melanoma | `E18_mouse_brain.ipynb` | 将胚胎脑的 RNA–ATAC 配置用于 Slide-tags 数据 |
| Mouse Breast Tumor | `human-skin.ipynb` | 将人皮肤的 RNA–ADT 配置用于 SPOTS 数据 |
| Mouse Embryo | `human-skin.ipynb` | 将人皮肤的 RNA–ADT 配置用于 DBiT 数据 |
| Human Breast Cancer | `human-skin.ipynb` | 将人皮肤的 RNA–ADT 配置用于 Visium 乳腺癌数据 |
| Human Skin | `human-skin.ipynb` | 对应教程中的人皮肤数据 |
| Mouse Thymus | `human-skin.ipynb` | 参考人皮肤的 RNA–ADT 配置（训练时损失值为 NaN，程序报错） |
| Mouse Postnatal Brain Slice1 | `E18_mouse_brain.ipynb` | 将胚胎脑的 RNA–ATAC 配置用于出生后脑切片 1 |
| Mouse Postnatal Brain Slice2 | `E18_mouse_brain.ipynb` | 参考胚胎脑的 RNA–ATAC 配置（运行时内存不足） |
| Human Renal ccRCC | `human-skin.ipynb` | 将人皮肤的 RNA–ADT 配置用于 Xenium 数据（显存不足） |
| CosMx Human Breast Cancer | `human-skin.ipynb` | 将人皮肤的 RNA–ADT 配置用于 CosMx 数据（显存不足） |

### COSMOS

| 模态组合 | 代表性脚本 | 参考教程 |
|---|---|---|
| RNA–ADT | `COSMOS_RNA_ADT.py` | `tutorial_DBiT_Seq_MouseEmbryo.ipynb` |
| RNA–ATAC | `COSMOS_RNA_ATAC.py` | `tutorial_ATAC_RNA_Seq_MouseBrain.ipynb` |

#### 各数据集与参考教程的对应关系

| 数据集 | 参考教程 | 与参考教程的对应关系 |
|---|---|---|
| Human Lymph Node Slice1 | `tutorial_DBiT_Seq_MouseEmbryo.ipynb` | 将 DBiT-seq 配置用于人淋巴结切片 1 |
| Human Lymph Node Slice2 | `tutorial_DBiT_Seq_MouseEmbryo.ipynb` | 将 DBiT-seq 配置用于人淋巴结切片 2 |
| Human Tonsil Slice1 | `tutorial_DBiT_Seq_MouseEmbryo.ipynb` | 将 DBiT-seq 配置用于人扁桃体切片 1 |
| Human Tonsil Slice2 | `tutorial_DBiT_Seq_MouseEmbryo.ipynb` | 将 DBiT-seq 配置用于人扁桃体切片 2 |
| Mouse Embryonic Brain E15.5 | `tutorial_ATAC_RNA_Seq_MouseBrain.ipynb` | 将小鼠脑配置用于 MISAR-seq E15.5，改用 Leiden 聚类 |
| Mouse Embryonic Brain E18.5 | `tutorial_ATAC_RNA_Seq_MouseBrain.ipynb` | 将小鼠脑配置用于 MISAR-seq E18.5，改用 Leiden 聚类 |
| Human Melanoma | `tutorial_ATAC_RNA_Seq_MouseBrain.ipynb` | 将小鼠脑配置用于 Slide-tags 数据，改用 Leiden 聚类 |
| Mouse Breast Tumor | `tutorial_DBiT_Seq_MouseEmbryo.ipynb` | 将 DBiT-seq 配置用于 SPOTS 数据 |
| Mouse Embryo | `tutorial_DBiT_Seq_MouseEmbryo.ipynb` | 对应教程中的 DBiT-seq 小鼠胚胎数据 |
| Human Breast Cancer | `tutorial_DBiT_Seq_MouseEmbryo.ipynb` | 将 DBiT-seq 配置用于 Visium 乳腺癌数据 |
| Human Skin | `tutorial_DBiT_Seq_MouseEmbryo.ipynb` | 将 DBiT-seq 配置用于 Spatial CITE-seq 数据 |
| Mouse Thymus | `tutorial_DBiT_Seq_MouseEmbryo.ipynb` | 将 DBiT-seq 配置用于 Stereo CITE-seq 数据 |
| Mouse Postnatal Brain Slice1 | `tutorial_ATAC_RNA_Seq_MouseBrain.ipynb` | 参考小鼠脑教程的训练配置，切片 1 改用 Leiden 聚类 |
| Mouse Postnatal Brain Slice2 | `tutorial_ATAC_RNA_Seq_MouseBrain.ipynb` | 参考小鼠脑教程的训练配置，切片 2 改用 Leiden 聚类 |
| Human Renal ccRCC | `tutorial_DBiT_Seq_MouseEmbryo.ipynb` | 将 DBiT-seq 训练配置用于 Xenium 数据 |
| CosMx Human Breast Cancer | `tutorial_DBiT_Seq_MouseEmbryo.ipynb` | 将 DBiT-seq 训练配置用于 CosMx 数据 |

### MISO

| 模态组合 | 代表性脚本 | 参考教程 |
|---|---|---|
| RNA–ADT | `MISO_RNA_ADT.py` | `tutorial.ipynb` |
| RNA–ATAC | `MISO_RNA_ATAC.py` | `tutorial.ipynb` |

#### 各数据集与参考教程的对应关系

| 数据集 | 参考教程 | 与参考教程的对应关系 |
|---|---|---|
| Human Lymph Node Slice1 | `tutorial.ipynb` | 保留教程中的 RNA 和蛋白输入，省略图像特征 |
| Human Lymph Node Slice2 | `tutorial.ipynb` | 保留教程中的 RNA 和蛋白输入，省略图像特征 |
| Human Tonsil Slice1 | `tutorial.ipynb` | 保留教程中的 RNA 和蛋白输入，省略图像特征 |
| Human Tonsil Slice2 | `tutorial.ipynb` | 保留教程中的 RNA 和蛋白输入，省略图像特征 |
| Mouse Embryonic Brain E15.5 | `tutorial.ipynb` | 以 ATAC 替换蛋白输入，按 ATAC 模态预处理，省略图像特征 |
| Mouse Embryonic Brain E18.5 | `tutorial.ipynb` | 以 ATAC 替换蛋白输入，按 ATAC 模态预处理，省略图像特征 |
| Human Melanoma | `tutorial.ipynb` | 以 ATAC 替换蛋白输入，按 ATAC 模态预处理，省略图像特征 |
| Mouse Breast Tumor | `tutorial.ipynb` | 保留教程中的 RNA 和蛋白输入，省略图像特征 |
| Mouse Embryo | `tutorial.ipynb` | 保留教程中的 RNA 和蛋白输入，省略图像特征 |
| Human Breast Cancer | `tutorial.ipynb` | 保留教程中的 RNA 和蛋白输入，省略图像特征 |
| Human Skin | `tutorial.ipynb` | 保留教程中的 RNA 和蛋白输入，省略图像特征 |
| Mouse Thymus | `tutorial.ipynb` | 保留教程中的 RNA 和蛋白输入，省略图像特征 |
| Mouse Postnatal Brain Slice1 | `tutorial.ipynb` | 以 ATAC 替换蛋白输入，按 ATAC 模态预处理，省略图像特征 |
| Mouse Postnatal Brain Slice2 | `tutorial.ipynb` | 以 ATAC 替换蛋白输入，按 ATAC 模态预处理，省略图像特征 |
| Human Renal ccRCC | `tutorial.ipynb` | 保留教程中的 RNA 和蛋白输入，省略图像特征 |
| CosMx Human Breast Cancer | `tutorial.ipynb` | 保留教程中的 RNA 和蛋白输入，省略图像特征 |

### PRAGA

| 模态组合 | 代表性脚本 | 参考教程 |
|---|---|---|
| RNA–ADT | `PRAGA_RNA_ADT.py` | `run.sh`（HLN 示例）及 `main.py` |
| RNA–ATAC | 未单独提供脚本 | `run.sh`（Mouse Brain 示例）及 `main.py` |

PRAGA 的两项重建损失权重（`RNA_weight`、`ADT_weight`）在 HLN 和 Mouse Brain 示例中分别为 `5/5` 和 `1/10`。本地基准测试采用 `1/1`。两项权重同时从 5 降至 1，保留了 RNA 与 ADT 重建项之间的相对比例，同时降低了它们相对于其他损失项的权重。

关于权重调整：采用 `1/1` 有助于在部分 RNA–ADT 数据集上稳定完成训练：使用 HLN 示例的 `5/5` 时，人淋巴结切片 1 在第 6 次运行时出现重建损失为 NaN 的情况，两张人扁桃体切片和小鼠胚胎数据在首次运行时即出现相同问题。原基准测试中，这 4 个数据集在 `1/1` 下均获得了 10 次运行结果。Human Breast Cancer 在两种权重下均出现 NaN。
5 个 RNA–ATAC 数据集在 `1/10` 和 `1/1` 下也均出现 NaN，因此未纳入 PRAGA 的定量比较。

| 数据集 | 示例权重复测（RNA–ADT `5/5`，RNA–ATAC `1/10`） | 基准测试权重 `1/1` |
|---|---|---|
| 00 · Human Lymph Node Slice1 | 第 6 次运行出现 NaN | 原实验完成 10 次 |
| 02 · Human Tonsil Slice1 | 第 1 次运行出现 NaN | 原实验完成 10 次 |
| 03 · Human Tonsil Slice2 | 第 1 次运行出现 NaN | 原实验完成 10 次 |
| 04 · Mouse Embryo | 第 1 次运行出现 NaN | 原实验完成 10 次 |
| 07 · Mouse Breast Tumor | 第 3 次运行出现 NaN | 原实验完成 10 次 |
| 08 · Human Breast Cancer | 第 1 次运行出现 NaN | 复测时第 1 次运行出现 NaN |
| 全部 5 个 RNA–ATAC 数据集（05、06、11、12、13） | 均在第 1 次运行出现 NaN | 复测时均在第 1 次运行出现 NaN |

#### 各数据集与参考教程的对应关系

| 数据集 | 参考教程 | 与参考教程的对应关系 |
|---|---|---|
| Human Lymph Node Slice1 | `run.sh`（HLN） | 参考人淋巴结示例，本地命令将两项重建权重从 5/5 调整为 1/1 |
| Human Lymph Node Slice2 | `run.sh`（HLN） | 参考人淋巴结示例，本地命令将两项重建权重从 5/5 调整为 1/1 |
| Human Tonsil Slice1 | `run.sh`（HLN） | 将 `10x` 分支用于人扁桃体切片 1 |
| Human Tonsil Slice2 | `run.sh`（HLN） | 将 `10x` 分支用于人扁桃体切片 2 |
| Mouse Embryonic Brain E15.5 | `run.sh`（Mouse Brain） | 复测时，`1/10` 和 `1/1` 下的重建损失均出现 NaN |
| Mouse Embryonic Brain E18.5 | `run.sh`（Mouse Brain） | 复测时，`1/10` 和 `1/1` 下的重建损失均出现 NaN |
| Human Melanoma | `run.sh`（Mouse Brain） | 复测时，`1/10` 和 `1/1` 下的重建损失均出现 NaN |
| Mouse Breast Tumor | `main.py` | 使用 `SPOTS` 分支 |
| Mouse Embryo | `run.sh`（HLN） | 将 `10x` 分支用于 DBiT-seq 数据 |
| Human Breast Cancer | `run.sh`（HLN） | 使用 `10x` 分支，`5/5` 和 `1/1` 下的重建损失均出现 NaN |
| Human Skin | `run.sh`（HLN） | 将 `10x` 分支用于人皮肤数据 |
| Mouse Thymus | `main.py` | 使用 `Stereo-CITE-seq` 分支 |
| Mouse Postnatal Brain Slice1 | `run.sh`（Mouse Brain） | 复测时，`1/10` 和 `1/1` 下的重建损失均出现 NaN |
| Mouse Postnatal Brain Slice2 | `run.sh`（Mouse Brain） | 复测时，`1/10` 和 `1/1` 下的重建损失均出现 NaN |
| Human Renal ccRCC | `run.sh`（HLN） | 将 `10x` 分支用于 Xenium 数据 |
| CosMx Human Breast Cancer | `run.sh`（HLN） | 将 `10x` 分支用于 CosMx 数据 |

### PRESENT

| 模态组合 | 代表性脚本 | 参考教程 |
|---|---|---|
| RNA–ADT | `run_PRESENT_script.py` | `Tutorial3_spatial-RNA-ADT-data_representation_HumanLymphNode.ipynb` |
| RNA–ATAC | `run_PRESENT_script.py` | `Tutorial4_spatial-RNA-ATAC-data_representation_MouseBrain.ipynb` |

两种模态组合均使用 Leiden 聚类。为使不同方法的空间域图能够按原始坐标逐点对齐，本地和公开版 `PRESENT/Main.py` 均将 RNA 和 ADT 的 `min_genes` 以及 ATAC 的 `min_features` 从 1 调整为 0，避免在这一步因零计数而删除细胞或空间点。

#### 各数据集与参考教程的对应关系

| 数据集 | 参考教程 | 与参考教程的对应关系 |
|---|---|---|
| Human Lymph Node Slice1 | Tutorial 3 | 对应教程中的人淋巴结数据 |
| Human Lymph Node Slice2 | Tutorial 3 | 将人淋巴结配置用于切片 2 |
| Human Tonsil Slice1 | Tutorial 3 | 将人淋巴结配置用于扁桃体切片 1 |
| Human Tonsil Slice2 | Tutorial 3 | 将人淋巴结配置用于扁桃体切片 2 |
| Mouse Embryonic Brain E15.5 | Tutorial 4 | 同为 MISAR-seq 数据，沿用 E18.5 的配置 |
| Mouse Embryonic Brain E18.5 | Tutorial 4 | 对应教程中的 E18.5 小鼠胚胎脑数据 |
| Human Melanoma | Tutorial 4 | 将小鼠胚胎脑配置用于 Slide-tags 数据 |
| Mouse Breast Tumor | Tutorial 3 | 将人淋巴结配置用于 SPOTS 数据 |
| Mouse Embryo | Tutorial 3 | 将人淋巴结配置用于 DBiT 数据 |
| Human Breast Cancer | Tutorial 3 | 将人淋巴结配置用于 Visium 乳腺癌数据 |
| Human Skin | Tutorial 3 | 将人淋巴结配置用于 Spatial CITE-seq 数据 |
| Mouse Thymus | Tutorial 3 | 将人淋巴结配置用于 Stereo CITE-seq 数据 |
| Mouse Postnatal Brain Slice1 | Tutorial 4 | 将胚胎脑配置用于出生后脑切片 1 |
| Mouse Postnatal Brain Slice2 | Tutorial 4 | 将胚胎脑配置用于出生后脑切片 2 |
| Human Renal ccRCC | Tutorial 3 | 将人淋巴结配置用于 Xenium 数据 |
| CosMx Human Breast Cancer | Tutorial 3 | 将人淋巴结配置用于 CosMx 数据 |

### SCIGMA

| 模态组合 | 代表性脚本 | 参考教程 |
|---|---|---|
| RNA–ADT | `SCIGMA_RNA_ADT.py` | Tutorial 2（SPOTS） |
| RNA–ATAC | `SCIGMA_RNA_ATAC.py` | Tutorial 1（Spatial ATAC-RNA-seq） |

为便于在原始空间坐标上逐点比较各方法的结果，基准测试保留全部细胞或空间点，并按 RNA 数据的原始顺序对齐另一模态。

#### 各数据集与参考教程的对应关系

| 数据集 | 参考教程 | 与参考教程的对应关系 |
|---|---|---|
| Human Lymph Node Slice1 | Tutorial 2 | 将 SPOTS 配置用于淋巴结切片 1 |
| Human Lymph Node Slice2 | Tutorial 2 | 将 SPOTS 配置用于淋巴结切片 2 |
| Human Tonsil Slice1 | Tutorial 2 | 将 SPOTS 配置用于扁桃体切片 1 |
| Human Tonsil Slice2 | Tutorial 2 | 将 SPOTS 配置用于扁桃体切片 2 |
| Mouse Embryonic Brain E15.5 | Tutorial 1 | 将空间 RNA–ATAC 配置用于 MISAR-seq E15.5 数据 |
| Mouse Embryonic Brain E18.5 | Tutorial 1 | 将空间 RNA–ATAC 配置用于 MISAR-seq E18.5 数据 |
| Human Melanoma | Tutorial 1 | 将空间 RNA–ATAC 配置用于 Slide-tags 数据 |
| Mouse Breast Tumor | Tutorial 2 | 同为 SPOTS 数据，将小鼠脾脏配置用于乳腺肿瘤 |
| Mouse Embryo | Tutorial 2 | 将 SPOTS 配置用于 DBiT 数据 |
| Human Breast Cancer | Tutorial 2 | 将 SPOTS 配置用于 Visium 乳腺癌数据 |
| Human Skin | Tutorial 2 | 将 SPOTS 配置用于 Spatial CITE-seq 数据 |
| Mouse Thymus | Tutorial 2 | 采用 `Stereo-CITE-seq` 预处理分支，沿用 SPOTS 的邻居数和训练参数 |
| Mouse Postnatal Brain Slice1 | Tutorial 1 | 沿用 Spatial ATAC-RNA-seq 配置 |
| Mouse Postnatal Brain Slice2 | Tutorial 1 | 沿用 Spatial ATAC-RNA-seq 配置 |
| Human Renal ccRCC | Tutorial 2 | 将 SPOTS 配置用于 Xenium 数据 |
| CosMx Human Breast Cancer | Tutorial 2 | 将 SPOTS 配置用于 CosMx 数据 |

### SEPAR

| 模态组合 | 代表性脚本 | 参考教程 |
|---|---|---|
| RNA–ADT | `SEPAR_all_data_run_script.py`（需将 ATAC 输入替换为 ADT） | `Tutorial4.ipynb` |
| RNA–ATAC | `SEPAR_all_data_run_script.py` | `Tutorial4.ipynb` |

#### 各数据集与参考教程的对应关系

| 数据集 | 参考教程 | 与参考教程的对应关系 |
|---|---|---|
| Human Lymph Node Slice1 | Tutorial 4 | 以 ADT 替换 ATAC，沿用教程的双模态分析流程 |
| Human Lymph Node Slice2 | Tutorial 4 | 以 ADT 替换 ATAC，沿用教程的双模态分析流程 |
| Human Tonsil Slice1 | Tutorial 4 | 以 ADT 替换 ATAC，沿用教程的双模态分析流程 |
| Human Tonsil Slice2 | Tutorial 4 | 以 ADT 替换 ATAC，沿用教程的双模态分析流程 |
| Mouse Embryonic Brain E15.5 | Tutorial 4 | 对应教程中的 MISAR-seq E15.5 小鼠胚胎脑数据 |
| Mouse Embryonic Brain E18.5 | Tutorial 4 | 同为 MISAR-seq 数据，沿用 E15.5 的配置 |
| Human Melanoma | Tutorial 4 | 将 MISAR-seq 的 RNA–ATAC 流程用于 Slide-tags 数据 |
| Mouse Breast Tumor | Tutorial 4 | 以 ADT 替换 ATAC，沿用教程的双模态分析流程 |
| Mouse Embryo | Tutorial 4 | 以 ADT 替换 ATAC，沿用教程的双模态分析流程 |
| Human Breast Cancer | Tutorial 4 | 以 ADT 替换 ATAC，沿用教程的双模态分析流程 |
| Human Skin | Tutorial 4 | 以 ADT 替换 ATAC，沿用教程的双模态分析流程 |
| Mouse Thymus | Tutorial 4 | 以 ADT 替换 ATAC，沿用教程的双模态分析流程 |
| Mouse Postnatal Brain Slice1 | Tutorial 4 | 将胚胎脑的 RNA–ATAC 流程用于出生后脑切片 1 |
| Mouse Postnatal Brain Slice2 | Tutorial 4 | 将胚胎脑的 RNA–ATAC 流程用于出生后脑切片 2 |
| Human Renal ccRCC | Tutorial 4 | 以 ADT 替换 ATAC，沿用教程的双模态分析流程 |
| CosMx Human Breast Cancer | Tutorial 4 | 以 ADT 替换 ATAC，沿用教程的双模态分析流程 |

### SMART

| 模态组合 | 代表性脚本 | 参考教程 |
|---|---|---|
| RNA–ADT | `SMART_RNA_ADT.py` | Tutorial 2（10x 人淋巴结） |
| RNA–ATAC | `SMART_RNA_ATAC.py` | Tutorial 3（MISAR-seq 小鼠胚胎脑） |

#### 各数据集与参考教程的对应关系

| 数据集 | 参考教程 | 与参考教程的对应关系 |
|---|---|---|
| Human Lymph Node Slice1 | Tutorial 2 | 对应教程中的 10x 人淋巴结数据 |
| Human Lymph Node Slice2 | Tutorial 2 | 将淋巴结配置用于切片 2 |
| Human Tonsil Slice1 | Tutorial 5 | 沿用教程 5 的预处理和训练参数，按教程 2 的单切片流程训练 |
| Human Tonsil Slice2 | Tutorial 5 | 沿用教程 5 的预处理和训练参数，按教程 2 的单切片流程训练 |
| Mouse Embryonic Brain E15.5 | Tutorial 3 | 同为 MISAR-seq 数据，沿用 E18.5 的配置 |
| Mouse Embryonic Brain E18.5 | Tutorial 3 | 对应教程中的 MISAR-seq E18.5 小鼠胚胎脑数据 |
| Human Melanoma | Tutorial 3 | 将 MISAR-seq 配置用于 Slide-tags 数据 |
| Mouse Breast Tumor | Tutorial 2 | 将淋巴结配置用于 SPOTS 数据 |
| Mouse Embryo | Tutorial 2 | 沿用淋巴结配置，按 22 个蛋白特征将 ADT 的 PCA 维度设为 22 |
| Human Breast Cancer | Tutorial 2 | 将淋巴结配置用于 Visium 乳腺癌数据 |
| Human Skin | Tutorial 2 | 将淋巴结配置用于 Spatial CITE-seq 数据 |
| Mouse Thymus | Tutorial 2 | 将淋巴结配置用于 Stereo CITE-seq 数据 |
| Mouse Postnatal Brain Slice1 | Tutorial 3 | 将 MISAR-seq 配置用于出生后脑切片 1 |
| Mouse Postnatal Brain Slice2 | Tutorial 3 | 将 MISAR-seq 配置用于出生后脑切片 2 |
| Human Renal ccRCC | Tutorial 2 | 沿用淋巴结配置，按 27 个蛋白特征将 ADT 的 PCA 维度设为 27 |
| CosMx Human Breast Cancer | Tutorial 2 | 将淋巴结配置用于 CosMx 数据 |

### SMMGCL

| 模态组合 | 代表性脚本 | 参考教程 |
|---|---|---|
| RNA–ADT | `SMMGCL_RNA_ADT.py` | `MSgenerate.py`（预处理）和 `MS_train.py`（训练） |
| RNA–ATAC | `SMMGCL_RNA_ATAC.py` | `MBgenerate.py`（预处理）和 `MB_train.py`（训练） |

#### 各数据集与参考教程的对应关系

| 数据集 | 参考教程 | 与参考教程的对应关系 |
|---|---|---|
| Human Lymph Node Slice1 | `MSgenerate.py`、`MS_train.py` | 将小鼠脾脏配置用于人淋巴结切片 1 |
| Human Lymph Node Slice2 | `MSgenerate.py`、`MS_train.py` | 将小鼠脾脏配置用于人淋巴结切片 2 |
| Human Tonsil Slice1 | `MSgenerate.py`、`MS_train.py` | 将小鼠脾脏配置用于人扁桃体切片 1 |
| Human Tonsil Slice2 | `MSgenerate.py`、`MS_train.py` | 将小鼠脾脏配置用于人扁桃体切片 2 |
| Mouse Embryonic Brain E15.5 | `MBgenerate.py`、`MB_train.py` | 将小鼠脑配置用于 MISAR-seq E15.5 数据 |
| Mouse Embryonic Brain E18.5 | `MBgenerate.py`、`MB_train.py` | 将小鼠脑配置用于 MISAR-seq E18.5 数据 |
| Human Melanoma | `MBgenerate.py`、`MB_train.py` | 将小鼠脑配置用于 Slide-tags 黑色素瘤数据 |
| Mouse Breast Tumor | `MSgenerate.py`、`MS_train.py` | 将小鼠脾脏配置用于 SPOTS 小鼠乳腺肿瘤数据 |
| Mouse Embryo | `MSgenerate.py`、`MS_train.py` | 将小鼠脾脏配置用于 DBiT 小鼠胚胎数据 |
| Human Breast Cancer | `MSgenerate.py`、`MS_train.py` | 将小鼠脾脏配置用于 Visium 人乳腺癌数据 |
| Human Skin | `MSgenerate.py`、`MS_train.py` | 将小鼠脾脏配置用于人皮肤数据 |
| Mouse Thymus | `MSgenerate.py`、`MS_train.py` | 将小鼠脾脏配置用于小鼠胸腺数据 |
| Mouse Postnatal Brain Slice1 | `MBgenerate.py`、`MB_train.py` | 将小鼠脑配置用于出生后小鼠脑切片 1 |
| Mouse Postnatal Brain Slice2 | `MBgenerate.py`、`MB_train.py` | 将小鼠脑配置用于出生后小鼠脑切片 2 |
| Human Renal ccRCC | `MSgenerate.py`、`MS_train.py` | 将小鼠脾脏配置用于 Xenium 肾透明细胞癌数据 |
| CosMx Human Breast Cancer | `MSgenerate.py`、`MS_train.py` | 将小鼠脾脏配置用于 CosMx 人乳腺癌数据 |

### SMOPCA

| 模态组合 | 代表性脚本 | 参考教程 |
|---|---|---|
| RNA–ADT | `SMOPCA_stereo_seq_pipline.py` | `Tutorial-Stereo-CITE-seq.ipynb` |
| RNA–ADT（Human Skin） | `01_spatial_seq_pipline_code.py`（本地实验脚本） | `Tutorial-Spatial-CITE-seq.ipynb` |
| RNA–ATAC | 未提供基准测试脚本 | 官方 `README.md` 中的基因活性矩阵预处理说明 |

#### 各数据集与参考教程的对应关系

| 数据集 | 参考教程 | 与参考教程的对应关系 |
|---|---|---|
| Human Lymph Node Slice1 | Stereo-CITE-seq | 将小鼠胸腺配置用于人淋巴结切片 1 |
| Human Lymph Node Slice2 | Stereo-CITE-seq | 将小鼠胸腺配置用于人淋巴结切片 2 |
| Human Tonsil Slice1 | Stereo-CITE-seq | 将小鼠胸腺配置用于人扁桃体切片 1 |
| Human Tonsil Slice2 | Stereo-CITE-seq | 将小鼠胸腺配置用于人扁桃体切片 2 |
| Mouse Embryonic Brain E15.5 | 官方 `README.md` | 未获得可用的 ATAC 基因活性矩阵，未纳入定量评估 |
| Mouse Embryonic Brain E18.5 | 官方 `README.md` | 未获得可用的 ATAC 基因活性矩阵，未纳入定量评估 |
| Human Melanoma | 官方 `README.md` | 未获得可用的 ATAC 基因活性矩阵，未纳入定量评估 |
| Mouse Breast Tumor | Stereo-CITE-seq | 将小鼠胸腺配置用于 SPOTS 数据 |
| Mouse Embryo | Stereo-CITE-seq | 将小鼠胸腺配置用于 DBiT 数据 |
| Human Breast Cancer | Stereo-CITE-seq | 将小鼠胸腺配置用于 Visium 乳腺癌数据 |
| Human Skin | Spatial-CITE-seq | 同为 Spatial-CITE-seq 数据，将人扁桃体配置用于人皮肤 |
| Mouse Thymus | Stereo-CITE-seq | 对应教程中的 Stereo-CITE-seq 小鼠胸腺数据 |
| Mouse Postnatal Brain Slice1 | 官方 `README.md` | 未获得可用的 ATAC 基因活性矩阵，未纳入定量评估 |
| Mouse Postnatal Brain Slice2 | 官方 `README.md` | 未获得可用的 ATAC 基因活性矩阵，未纳入定量评估 |
| Human Renal ccRCC | Stereo-CITE-seq | 将小鼠胸腺配置用于 Xenium 数据 |
| CosMx Human Breast Cancer | Stereo-CITE-seq | 将小鼠胸腺配置用于 CosMx 数据 |

### spaMGCN

| 模态组合 | 代表性脚本 | 参考教程 |
|---|---|---|
| RNA–ADT | `SpaMGCN_RNA_ADT.py` | `test  S1.ipynb` |
| RNA–ATAC | `SpaMGCN_RNA_ATAC.py` | `test  MouseE15.ipynb` |

#### 各数据集与参考教程的对应关系

| 数据集 | 参考教程 | 与参考教程的对应关系 |
|---|---|---|
| Human Lymph Node Slice1 | `test  S1.ipynb` | 对应教程中的人淋巴结切片 1 |
| Human Lymph Node Slice2 | `test  S2.ipynb` | 对应教程中的人淋巴结切片 2 |
| Human Tonsil Slice1 | `test  S1.ipynb` | 同为 Visium 数据，沿用淋巴结切片 1 的配置 |
| Human Tonsil Slice2 | `test  S1.ipynb` | 同为 Visium 数据，沿用淋巴结切片 1 的配置 |
| Mouse Embryonic Brain E15.5 | `test  MouseE15.ipynb` | 对应教程中的 E15.5 小鼠胚胎脑 |
| Mouse Embryonic Brain E18.5 | `test  MouseE15.ipynb` | 同为 MISAR-seq 数据，沿用 E15.5 的配置 |
| Human Melanoma | `test  MouseE15.ipynb` | 参考 MouseE15 的双模态配置，针对黑色素瘤调整 |
| Mouse Breast Tumor | `test  spleen.ipynb` | 同为 SPOTS 数据，将小鼠脾脏配置用于乳腺肿瘤 |
| Mouse Embryo | `test  S1.ipynb` | 将 S1 的 RNA–ADT 配置用于 DBiT 数据 |
| Human Breast Cancer | `test  S1.ipynb` | 同为 Visium 数据，沿用淋巴结切片 1 的配置 |
| Human Skin | `test  S1.ipynb` | 将 S1 的 RNA–ADT 配置用于 Spatial CITE-seq 数据 |
| Mouse Thymus | `test  thymus.ipynb` | 对应教程中的小鼠胸腺数据 |
| Mouse Postnatal Brain Slice1 | `test  MouseE15.ipynb` | 将胚胎脑的 RNA–ATAC 配置用于出生后脑切片 1 |
| Mouse Postnatal Brain Slice2 | `test  MouseE15.ipynb` | 将胚胎脑的 RNA–ATAC 配置用于出生后脑切片 2 |
| Human Renal ccRCC | `test  S1.ipynb` | 将 S1 的 RNA–ADT 配置用于 Xenium 数据 |
| CosMx Human Breast Cancer | `test  S1.ipynb` | 将 S1 的 RNA–ADT 配置用于 CosMx 数据 |

### SpaMICS

| 模态组合 | 代表性脚本 | 参考教程 |
|---|---|---|
| RNA–ADT | `SpaMICS_for_all_data.py` | `main.py` 和 `load_data.py`（RNA–ADT 分支） |
| RNA–ATAC | `SpaMICS_for_all_data.py` | `main.py` 和 `load_data.py`（RNA–ATAC 分支） |

#### 各数据集与参考教程的对应关系

| 数据集 | 参考教程 | 与参考教程的对应关系 |
|---|---|---|
| Human Lymph Node Slice1 | `main.py`（RNA–ADT） | 对应人淋巴结示例，使用切片 1 |
| Human Lymph Node Slice2 | `main.py`（RNA–ADT） | 对应人淋巴结示例，使用切片 2 |
| Human Tonsil Slice1 | `main.py`（RNA–ADT） | 参考人扁桃体示例，单独分析切片 1 |
| Human Tonsil Slice2 | `main.py`（RNA–ADT） | 参考人扁桃体示例，单独分析切片 2 |
| Mouse Embryonic Brain E15.5 | `main.py`（RNA–ATAC） | 参考 MISAR-seq E15.5 分支，损失权重沿用 `opt.py` 默认值 |
| Mouse Embryonic Brain E18.5 | `main.py`（RNA–ATAC） | 参考 MISAR-seq E18.5 分支，损失权重沿用 `opt.py` 默认值 |
| Human Melanoma | `main.py`（RNA–ATAC） | 对应人黑色素瘤示例，使用 Slide-tags 数据 |
| Mouse Breast Tumor | `main.py`（RNA–ADT） | 采用 RNA–ADT 流程，损失权重与人黑色素瘤分支一致 |
| Mouse Embryo | `main.py`（RNA–ADT） | 将 RNA–ADT 默认配置用于 DBiT 数据 |
| Human Breast Cancer | `main.py`（RNA–ADT） | 对应人乳腺癌示例 |
| Human Skin | `main.py`（RNA–ADT） | 将人乳腺癌分支的 RNA–ADT 配置用于人皮肤数据 |
| Mouse Thymus | `main.py`（RNA–ADT） | 将人乳腺癌分支的 RNA–ADT 配置用于小鼠胸腺数据 |
| Mouse Postnatal Brain Slice1 | `main.py`（RNA–ATAC） | 将小鼠脑 RNA–ATAC 配置用于出生后脑切片 1 |
| Mouse Postnatal Brain Slice2 | `main.py`（RNA–ATAC） | 将小鼠脑 RNA–ATAC 配置用于出生后脑切片 2 |
| Human Renal ccRCC | `main.py`（RNA–ADT） | 将 RNA–ADT 默认配置用于 Xenium 数据 |
| CosMx Human Breast Cancer | `main.py`（RNA–ADT） | 将 RNA–ADT 默认配置用于 CosMx 数据 |

### SpaMode

| 模态组合 | 代表性脚本 | 参考教程 |
|---|---|---|
| RNA–ADT | `SpaMode_RNA_ADT.py` | `SpaMode_HLN_A1.ipynb` |
| RNA–ATAC | `SpaMode_RNA_ATAC.py` | `SpaMode_MISAR_E13.ipynb` |

#### 各数据集与参考教程的对应关系

| 数据集 | 参考教程 | 与参考教程的对应关系 |
|---|---|---|
| Human Lymph Node Slice1 | `SpaMode_HLN_A1.ipynb` | 对应 `HLN/A1` 配置 |
| Human Lymph Node Slice2 | `SpaMode_HLN_A1.ipynb` | 对应 `HLN/D1` 配置 |
| Human Tonsil Slice1 | `SpaMode_HLN_A1.ipynb` | 采用 `HT/S1` 配置，单独分析切片 1 |
| Human Tonsil Slice2 | `SpaMode_HLN_A1.ipynb` | 采用 `HT/S2` 配置，单独分析切片 2 |
| Mouse Embryonic Brain E15.5 | `SpaMode_MISAR_E13.ipynb` | 采用 `MISAR/E15_5` 配置 |
| Mouse Embryonic Brain E18.5 | `SpaMode_MISAR_E13.ipynb` | 采用 `MISAR/E18_5` 配置 |
| Human Melanoma | `SpaMode_MISAR_E13.ipynb` | 训练参数与 `MISAR/E15_5` 一致 |
| Mouse Breast Tumor | `SpaMode_HLN_A1.ipynb` | 沿用 `HLN/A1` 训练参数 |
| Mouse Embryo | `SpaMode_HLN_A1.ipynb` | 沿用 `HLN/A1` 训练参数，蛋白 PCA 降至 22 维 |
| Human Breast Cancer | `SpaMode_HLN_A1.ipynb` | 沿用 `HLN/A1` 训练参数 |
| Human Skin | `SpaMode_HLN_A1.ipynb` | 沿用 `HLN/A1` 训练参数 |
| Mouse Thymus | `SpaMode_HLN_A1.ipynb` | 沿用 `HLN/A1` 训练参数 |
| Mouse Postnatal Brain Slice1 | `SpaMode_MISAR_E13.ipynb` | 采用 `Mouse_Brain/ATAC` 配置 |
| Mouse Postnatal Brain Slice2 | `SpaMode_MISAR_E13.ipynb` | 采用 `Mouse_Brain/ATAC` 配置 |
| Human Renal ccRCC | `SpaMode_HLN_A1.ipynb` | 沿用 Human Breast Cancer 的 RNA–ADT 配置，蛋白 PCA 降至 27 维 |
| CosMx Human Breast Cancer | `SpaMode_HLN_A1.ipynb` | 沿用 Human Breast Cancer 的 RNA–ADT 配置 |

### SpaMosaic

| 模态组合 | 代表性脚本 | 参考教程 |
|---|---|---|
| RNA–ADT | `SpaMosaic_RNA_ADT.py` | `Tonsil_vertical_beta.ipynb` |
| RNA–ATAC | `SpaMosaic_RNA_ATAC.py` | `MB_vertical_beta.ipynb` |

#### 各数据集与参考教程的对应关系

| 数据集 | 参考教程 | 与参考教程的对应关系 |
|---|---|---|
| Human Lymph Node Slice1 | `Tonsil_vertical_beta.ipynb` | 将人扁桃体单切片配置用于人淋巴结切片 1 |
| Human Lymph Node Slice2 | `Tonsil_vertical_beta.ipynb` | 将人扁桃体单切片配置用于人淋巴结切片 2 |
| Human Tonsil Slice1 | `Tonsil_vertical_beta.ipynb` | 沿用人扁桃体垂直整合流程，单独分析切片 1 |
| Human Tonsil Slice2 | `Tonsil_vertical_beta.ipynb` | 沿用人扁桃体垂直整合流程，单独分析切片 2 |
| Mouse Embryonic Brain E15.5 | `MB_vertical_beta.ipynb` | 将小鼠脑单切片配置用于 MISAR-seq E15.5 数据 |
| Mouse Embryonic Brain E18.5 | `MB_vertical_beta.ipynb` | 将小鼠脑单切片配置用于 MISAR-seq E18.5 数据 |
| Human Melanoma | `MB_vertical_beta.ipynb` | 将小鼠脑单切片配置用于 Slide-tags 黑色素瘤数据 |
| Mouse Breast Tumor | `Tonsil_vertical_beta.ipynb` | 将人扁桃体单切片配置用于 SPOTS 小鼠乳腺肿瘤数据 |
| Mouse Embryo | `Tonsil_vertical_beta.ipynb` | 将人扁桃体单切片配置用于 DBiT 小鼠胚胎数据 |
| Human Breast Cancer | `Tonsil_vertical_beta.ipynb` | 将人扁桃体单切片配置用于 Visium 人乳腺癌数据 |
| Human Skin | `Tonsil_vertical_beta.ipynb` | 将人扁桃体单切片配置用于人皮肤数据 |
| Mouse Thymus | `Tonsil_vertical_beta.ipynb` | 将人扁桃体单切片配置用于小鼠胸腺数据 |
| Mouse Postnatal Brain Slice1 | `MB_vertical_beta.ipynb` | 将小鼠脑单切片配置用于出生后小鼠脑切片 1 |
| Mouse Postnatal Brain Slice2 | `MB_vertical_beta.ipynb` | 将小鼠脑单切片配置用于出生后小鼠脑切片 2 |
| Human Renal ccRCC | `Tonsil_vertical_beta.ipynb` | 将人扁桃体单切片配置用于 Xenium 肾透明细胞癌数据 |
| CosMx Human Breast Cancer | `Tonsil_vertical_beta.ipynb` | 将人扁桃体单切片配置用于 CosMx 人乳腺癌数据 |

### SpaMultiVAE

| 模态组合 | 代表性脚本 | 参考教程 |
|---|---|---|
| RNA–ADT | `SpaMultiVAE_all_data.py` | `spaMultiVAE_tutorial.ipynb` |
| RNA–ATAC | `SpaMultiVAE_all_data.py`（需切换输入并启用 ATAC 预处理） | `spaMultiVAE_tutorial.ipynb` |

#### 各数据集与参考教程的对应关系

| 数据集 | 参考教程 | 与参考教程的对应关系 |
|---|---|---|
| Human Lymph Node Slice1 | `spaMultiVAE_tutorial.ipynb` | 沿用 RNA–ADT 联合建模流程 |
| Human Lymph Node Slice2 | `spaMultiVAE_tutorial.ipynb` | 沿用 RNA–ADT 联合建模流程 |
| Human Tonsil Slice1 | `spaMultiVAE_tutorial.ipynb` | 参考人扁桃体示例，单独分析切片 1 |
| Human Tonsil Slice2 | `spaMultiVAE_tutorial.ipynb` | 参考人扁桃体示例，单独分析切片 2 |
| Mouse Embryonic Brain E15.5 | `spaMultiVAE_tutorial.ipynb` | 将教程中的蛋白输入替换为预处理后的 ATAC 峰矩阵 |
| Mouse Embryonic Brain E18.5 | `spaMultiVAE_tutorial.ipynb` | 将教程中的蛋白输入替换为预处理后的 ATAC 峰矩阵 |
| Human Melanoma | `spaMultiVAE_tutorial.ipynb` | 将教程中的蛋白输入替换为预处理后的 ATAC 峰矩阵 |
| Mouse Breast Tumor | `spaMultiVAE_tutorial.ipynb` | 沿用 RNA–ADT 联合建模流程 |
| Mouse Embryo | `spaMultiVAE_tutorial.ipynb` | 沿用 RNA–ADT 联合建模流程 |
| Human Breast Cancer | `spaMultiVAE_tutorial.ipynb` | 沿用 RNA–ADT 联合建模流程 |
| Human Skin | `spaMultiVAE_tutorial.ipynb` | 沿用 RNA–ADT 联合建模流程 |
| Mouse Thymus | `spaMultiVAE_tutorial.ipynb` | 沿用 RNA–ADT 联合建模流程 |
| Mouse Postnatal Brain Slice1 | `spaMultiVAE_tutorial.ipynb` | 将教程中的蛋白输入替换为预处理后的 ATAC 峰矩阵 |
| Mouse Postnatal Brain Slice2 | `spaMultiVAE_tutorial.ipynb` | 将教程中的蛋白输入替换为预处理后的 ATAC 峰矩阵，批量大小设为 256 |
| Human Renal ccRCC | `spaMultiVAE_tutorial.ipynb` | 沿用 RNA–ADT 联合建模流程，批量大小设为 256 |
| CosMx Human Breast Cancer | `spaMultiVAE_tutorial.ipynb` | 沿用 RNA–ADT 联合建模流程，批量大小设为 256 |

### SpaMV

| 模态组合 | 代表性脚本 | 参考教程 |
|---|---|---|
| RNA–ADT | `SpaMV_RNA_ADT.py` | `Tutorial_realworld.ipynb`（`Mouse_Thymus` 分支） |
| RNA–ATAC | `SpaMV_RNA_ATAC.py` | `Tutorial_realworld.ipynb`（`Mouse_Embryo` 分支） |

两种模态组合均采用教程中的空间域聚类流程。为便于在原始空间坐标上逐点比较各方法的结果，基准测试保留全部细胞或空间点，并按 RNA 数据的原始顺序对齐另一模态。

#### 各数据集与参考教程的对应关系

| 数据集 | 参考教程 | 与参考教程的对应关系 |
|---|---|---|
| Human Lymph Node Slice1 | `Mouse_Thymus` | 将小鼠胸腺配置用于人淋巴结切片 1 |
| Human Lymph Node Slice2 | `Mouse_Thymus` | 将小鼠胸腺配置用于人淋巴结切片 2 |
| Human Tonsil Slice1 | `Mouse_Thymus` | 将小鼠胸腺配置用于人扁桃体切片 1 |
| Human Tonsil Slice2 | `Mouse_Thymus` | 将小鼠胸腺配置用于人扁桃体切片 2 |
| Mouse Embryonic Brain E15.5 | `Mouse_Embryo` | 将小鼠胚胎配置用于 MISAR-seq E15.5 数据 |
| Mouse Embryonic Brain E18.5 | `Mouse_Embryo` | 将小鼠胚胎配置用于 MISAR-seq E18.5 数据 |
| Human Melanoma | `Mouse_Embryo` | 将小鼠胚胎配置用于 Slide-tags 黑色素瘤数据 |
| Mouse Breast Tumor | `Mouse_Thymus` | 将小鼠胸腺配置用于 SPOTS 小鼠乳腺肿瘤数据 |
| Mouse Embryo | `Mouse_Thymus` | 按 RNA–ADT 模态组合选用小鼠胸腺分支 |
| Human Breast Cancer | `Mouse_Thymus` | 将小鼠胸腺配置用于 Visium 人乳腺癌数据 |
| Human Skin | `Mouse_Thymus` | 将小鼠胸腺配置用于人皮肤数据 |
| Mouse Thymus | `Mouse_Thymus` | 对应教程中的小鼠胸腺数据 |
| Mouse Postnatal Brain Slice1 | `Mouse_Embryo` | 将小鼠胚胎配置用于出生后小鼠脑切片 1 |
| Mouse Postnatal Brain Slice2 | `Mouse_Embryo` | 将小鼠胚胎配置用于出生后小鼠脑切片 2 |
| Human Renal ccRCC | `Mouse_Thymus` | 按 RNA–ADT 模态组合选用小鼠胸腺分支 |
| CosMx Human Breast Cancer | `Mouse_Thymus` | 将小鼠胸腺配置用于 CosMx 人乳腺癌数据 |

### SpatialCOC

| 模态组合 | 代表性脚本 | 参考教程 |
|---|---|---|
| RNA–ADT | `SpatialCOC_RNA_ADT.py` | `Tutorial_5_Mouse_Thymus.ipynb` |
| RNA–ATAC | `SpatialCOC_RNA_ATAC.py` | `Tutorial_3_Mouse_Brain.ipynb` |

RNA–ADT 基线实验沿用教程 5 的训练配置和 mclust 聚类。RNA–ATAC 基线实验沿用教程 3 的训练配置，代码教程使用mclust聚类，但是后续再基于学习到的laten embdding，使用leiden聚类进行分辨率检索，确保与官方一致。

#### 各数据集与参考教程的对应关系

| 数据集 | 参考教程 | 与参考教程的对应关系 |
|---|---|---|
| Human Lymph Node Slice1 | 教程 5（Mouse Thymus） | 将小鼠胸腺训练配置用于人淋巴结切片 1 |
| Human Lymph Node Slice2 | 教程 5（Mouse Thymus） | 将小鼠胸腺训练配置用于人淋巴结切片 2 |
| Human Tonsil Slice1 | 教程 5（Mouse Thymus） | 将小鼠胸腺训练配置用于人扁桃体切片 1 |
| Human Tonsil Slice2 | 教程 5（Mouse Thymus） | 将小鼠胸腺训练配置用于人扁桃体切片 2 |
| Mouse Embryonic Brain E15.5 | 教程 3（Mouse Brain） | 将小鼠脑训练配置用于MISAR-seq E15.5 数据 |
| Mouse Embryonic Brain E18.5 | 教程 3（Mouse Brain） | 将小鼠脑训练配置用于MISAR-seq E18.5 数据 |
| Human Melanoma | 教程 3（Mouse Brain） | 将小鼠脑训练配置用于Slide-tags 黑色素瘤数据 |
| Mouse Breast Tumor | 教程 5（Mouse Thymus） | 将小鼠胸腺训练配置用于SPOTS 小鼠乳腺肿瘤数据 |
| Mouse Embryo | 教程 5（Mouse Thymus） | 将小鼠胸腺训练配置用于DBiT 小鼠胚胎数据 |
| Human Breast Cancer | 教程 5（Mouse Thymus） | 将小鼠胸腺训练配置用于Visium 人乳腺癌数据 |
| Human Skin | 教程 5（Mouse Thymus） | 将小鼠胸腺训练配置用于人皮肤数据 |
| Mouse Thymus | 教程 5（Mouse Thymus） | 对应教程中的小鼠胸腺数据 |
| Mouse Postnatal Brain Slice1 | 教程 3（Mouse Brain） | 将小鼠脑训练配置用于出生后小鼠脑切片 1 |
| Mouse Postnatal Brain Slice2 | 教程 3（Mouse Brain） | 将小鼠脑训练配置用于出生后小鼠脑切片 2 |
| Human Renal ccRCC | 教程 5（Mouse Thymus） | 将小鼠胸腺训练配置用于Xenium 肾透明细胞癌数据 |
| CosMx Human Breast Cancer | 教程 5（Mouse Thymus） | 将小鼠胸腺训练配置用于CosMx 人乳腺癌数据 |

### SpatialGlue

| 模态组合 | 代表性脚本 | 参考教程 |
|---|---|---|
| RNA–ADT | `SpatialGlue_RNA_ADT.py` | 教程 1（10x 人淋巴结） |
| RNA–ADT | `00_SpatialGlue_10X_pipline.ipynb`（本地基线实验） | 教程 2（Stereo-CITE-seq 小鼠胸腺）、教程 3（SPOTS 小鼠脾脏） |
| RNA–ATAC | `SpatialGlue_RNA_ATAC.py` | 教程 4（Spatial-epigenome-transcriptome 小鼠脑） |

为便于按原始空间坐标逐点比较各方法的结果，Stereo-CITE-seq 和 RNA–ATAC 基线实验保留全部细胞或空间点。各数据集均采用 mclust 聚类。

#### 各数据集与参考教程的对应关系

| 数据集 | 参考教程 | 与参考教程的对应关系 |
|---|---|---|
| Human Lymph Node Slice1 | 教程 1（10x） | 沿用教程中的 10x 人淋巴结配置分析切片 1 |
| Human Lymph Node Slice2 | 教程 1（10x） | 沿用教程中的 10x 人淋巴结配置分析切片 2 |
| Human Tonsil Slice1 | 教程 1（10x） | 将 10x 人淋巴结配置用于人扁桃体切片 1 |
| Human Tonsil Slice2 | 教程 1（10x） | 将 10x 人淋巴结配置用于人扁桃体切片 2 |
| Mouse Embryonic Brain E15.5 | 教程 4（Spatial-epigenome-transcriptome） | 将小鼠脑 RNA–ATAC 配置用于MISAR-seq E15.5 数据 |
| Mouse Embryonic Brain E18.5 | 教程 4（Spatial-epigenome-transcriptome） | 将小鼠脑 RNA–ATAC 配置用于MISAR-seq E18.5 数据 |
| Human Melanoma | 教程 4（Spatial-epigenome-transcriptome） | 将小鼠脑 RNA–ATAC 配置用于Slide-tags 黑色素瘤数据 |
| Mouse Breast Tumor | 教程 3（SPOTS） | 将小鼠脾脏的 SPOTS 配置用于小鼠乳腺肿瘤数据 |
| Mouse Embryo | 教程 1（10x） | 将 10x 人淋巴结配置用于DBiT 小鼠胚胎数据 |
| Human Breast Cancer | 教程 1（10x） | 将 10x 人淋巴结配置用于Visium 人乳腺癌数据 |
| Human Skin | 教程 1（10x） | 将 10x 人淋巴结配置用于人皮肤数据 |
| Mouse Thymus | 教程 2（Stereo-CITE-seq） | 对应教程中的小鼠胸腺数据 |
| Mouse Postnatal Brain Slice1 | 教程 4（Spatial-epigenome-transcriptome） | 将小鼠脑 RNA–ATAC 配置用于出生后小鼠脑切片 1 |
| Mouse Postnatal Brain Slice2 | 教程 4（Spatial-epigenome-transcriptome） | 将小鼠脑 RNA–ATAC 配置用于出生后小鼠脑切片 2 |
| Human Renal ccRCC | 教程 1（10x） | 将 10x 人淋巴结配置用于Xenium 肾透明细胞癌数据 |
| CosMx Human Breast Cancer | 教程 1（10x） | 将 10x 人淋巴结配置用于CosMx 人乳腺癌数据 |
