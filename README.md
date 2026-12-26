# SpaMBench: Spatial Multi-omics Benchmark

SpaMBench is a benchmark for evaluating spatial multi-omics integration methods across diverse datasets, tasks, and perturbation settings. This repository provides the benchmark pipelines, evaluation and visualization code, and dataset documentation.

## Framework

![Overview of the benchmarking framework](Framework/Pipeline_preview.png)

## Dataset

The benchmark includes 16 spatial datasets. Dataset names, platforms, sample counts, annotated cell types, and reference cluster numbers are listed in [DATASETS.md](datasets/DATASETS.md).

All datasets used in the benchmark are available on [Zenodo](https://doi.org/10.5281/zenodo.23655056).

## Methods

The table lists the multi-omics methods implemented in this benchmark and links to their original repositories. Benchmark scripts are organized under `Benchmark/Multi-omics Methods/` by method and input modality.

| Method | Original repository |
|---|---|
| CANDIES | [YeLiu-Lab/CANDIES](https://github.com/YeLiu-Lab/CANDIES) |
| COSMOS | [Lin-Xu-lab/COSMOS](https://github.com/Lin-Xu-lab/COSMOS) |
| MISO | [kpcoleman/miso](https://github.com/kpcoleman/miso) |
| PRESENT | [lizhen18THU/PRESENT](https://github.com/lizhen18THU/PRESENT) |
| PRAGA | [Xubin-s-Lab/PRAGA](https://github.com/Xubin-s-Lab/PRAGA) |
| SCIGMA | [YMa-lab/SCIGMA](https://github.com/YMa-lab/SCIGMA) |
| SEPAR | [zerovain/SEPAR](https://github.com/zerovain/SEPAR) |
| SMART | [Xubin-s-Lab/SMART-main](https://github.com/Xubin-s-Lab/SMART-main) |
| SMMGCL | [cs-wangbo/SMMGCL](https://github.com/cs-wangbo/SMMGCL) |
| SMOPCA | [cmhimself/SMOPCA](https://github.com/cmhimself/SMOPCA) |
| SpaMGCN | [hongfeiZhang-source/spaMGCN](https://github.com/hongfeiZhang-source/spaMGCN) |
| SpaMICS | [SZU-CGC/SpaMICS](https://github.com/SZU-CGC/SpaMICS) |
| SpaMode | [bridge1924/SpaMode](https://github.com/bridge1924/SpaMode) |
| SpaMosaic | [JinmiaoChenLab/SpaMosaic](https://github.com/JinmiaoChenLab/SpaMosaic) |
| SpaMultiVAE | [ttgump/spaVAE](https://github.com/ttgump/spaVAE) |
| SpaMV | [ericcombiolab/SpaMV](https://github.com/ericcombiolab/SpaMV) |
| SpatialCOC | [xjtu-omics/SpatialCOC](https://github.com/xjtu-omics/SpatialCOC) |
| SpatialGlue | [JinmiaoChenLab/SpatialGlue](https://github.com/JinmiaoChenLab/SpatialGlue) |

### Environment setup

Each method has its own software requirements. We recommend creating a separate environment for each method and following the installation instructions and dependency versions in its linked original repository. 

## Usage

Start with the [benchmark guide](Benchmark/README.md) ([Chinese version](Benchmark/README_zh-CN.md)). It maps each dataset to the reference tutorials for each method, describes dataset-specific adaptations, and notes cases where a method did not yield usable results.

Before running a pipeline, set up the method’s environment as described in its original repository. Select the script for your modality combination, update the input and output paths, and check the annotation field and target cluster count for your dataset. For paired modalities, verify that cell or spot identifiers match and appear in the same order.

- [Multi-omics methods](Benchmark/Multi-omics%20Methods/) — Representative scripts for 18 spatial multi-omics integration methods.
- [Single-omics methods](Benchmark/Single-omic%20Methods/) — Baseline pipelines for GraphST, SEDR, and STAGATE.
- [Evaluation](Eval/) — Code for evaluating integration and reconstruction performance.
- [Visualization](visualization/) — Scripts for plotting spatial domain maps and benchmark boxplots.
- [Impact analysis](Impact%20analysis/) — Noise, joint and single-modality masking, spatial coordinate perturbation, and post-processing. The [random seed analysis](Impact%20analysis/seed_analysis.py) uses SpaMosaic as an example.
- [Dataset table](datasets/DATASETS.md) — The platform, cell or spot count, number of annotated cell types (where available), and target cluster count for each dataset.

## License

Original SpaMBench code is released under the [MIT License](LICENSE). Third-party code remains subject to its respective licenses and copyright notices.
