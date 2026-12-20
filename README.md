# PyrMol: A Knowledge-Structured Pyramid Graph Framework for Generalizable Molecular Property Prediction
## Introduction

<p align="justify">
Expert pharmaceutical chemists interpret molecular structures through a hierarchical process, from local functional moieties and spatial pharmacophores to macroscopic pharmacological and physicochemical profiles. However, conventional graph neural networks often treat molecules as single-scale atomic graphs, overlooking such high-level chemical intuition. To bridge this gap, we propose PyrMol, a knowledge-structured pyramid representation learning framework. PyrMol constructs heterogeneous hierarchical graphs to orchestrate information flow across atomic, subgraph, and molecular levels. At the subgraph level, it integrates three complementary expert views: functional groups, pharmacophores, and retrosynthetic fragments. To harmonize explicit domain priors with implicit computational semantics, we introduce an adaptive Multi-source Knowledge Enhancement and Fusion module that balances complementarity and redundancy among knowledge sources. A hierarchical contrastive learning strategy further promotes cross-scale semantic consistency. Experiments on ten benchmark datasets show that PyrMol outperforms 14 classical and state-of-the-art baselines. Its plug-and-play pyramid graph also improves existing GNN architectures. Overall, PyrMol provides a data-knowledge dual-driven framework for molecular property prediction and AI-aided drug discovery.
  
As shown in Figure, PyrMol consists of three core components. First, we construct a Heterogeneous Pyramid Molecular Graph (A) to represent each molecule at atomic, subgraph, and molecular levels. Second, a knowledge-guided heterogeneous message passing neural network with an adaptive fusion module (B) updates multi-scale representations. This module integrates multi-source knowledge into a unified subgraph-fused embedding whose dimension is aligned with atom- and molecule-level embeddings for cross-scale interactions. Third, a hierarchical contrastive learning strategy (C) regularizes and aligns representations across the three levels. The aligned features are then concatenated and fed into a fully connected network for downstream prediction.
</p>


<div align=center>
<img src="./PyrMol.jpg" alt="TOC" align=center />
</div>

## Preparation
Clone this repository by " https://github.com/lyj363636/PyrMol.git"
PyrMol is implemented in Pytorch and execute on a one NVIDIA Tesla a100 (40G) GPU. The node and edge features are processed by the open-source package RDKit.

## Environment
PyrMol primarily relies on the following Python pcakages:
- python=3.12.11
- cuda=12.4
- torch=2.4.0
- numpy=1.26.4
- pandas=2.3.1
- scipy=1.13.1
- tqdm=4.67.1
- scikit-learn=1.7.1
- dgl=2.4.0
  

In case you want to use conda for your own installation please create a new PyrMol environment.
We showed an example of creating an environment.
```sh
conda create -n PyrMol python=3.12.11
conda activate PyrMol
conda install pytorch==2.4.0 pytorch-cuda=12.4 -c pytorch -c nvidia
conda install scikit-learn=1.7.1 pandas=2.3.1 numpy=1.26.4 scipy=1.13.1 -c conda-forge
```

Or you can use the provided [environment.yml](./environment.yml) to create all the required dependency packages.
```sh
conda env create -f environment.yml
```

## Data
<p align="justify">

To ensure a fair and robust comparison across benchmark datasets, we conduct 25 repeated splits using distinct random seeds, partitioning every dataset into training, validation, and test sets with a ratio of 0.8/0.1/0.1:

- **Random scaffold splitting (8 datasets):** Applied to single-task classification (**BBBP**, **BACE**, and **HIV**), regression (**ESOL**, **FreeSolv**, and **Lipophilicity**), and compact multi-task benchmarks (**ClinTox** and **SIDER**) to evaluate out-of-distribution generalization with strict structural separation between splits.
- **Repeated random splitting (2 datasets):** Applied to the large-scale, sparse multi-task toxicology benchmarks (**Tox21** and **ToxCast**), following MoleculeNet recommendations to avoid single-class or empty test assays under strict scaffold partitioning.

We evaluate ten benchmark molecular datasets in total: **BACE**, **BBBP** (Blood-Brain Barrier Permeability), **HIV**, **ClinTox**, **Tox21**, **SIDER**, and **ToxCast** for classification tasks, and **ESOL**, **FreeSolv**, and **Lipophilicity** for regression tasks. All datasets and corresponding splits are stored in `Datasets_demo.zip`.

</p>

Firstly,

```sh
unzip Datasets_demo.zip
```

We provide ".csv" files of datasets, which contains "bace", "bbbp", "hiv", "freesolv", "lipophilicity", "eslo", "clintox", "sider", "tox21", and "toxcast".

For single task datasets, like "bbbp", "bace", "hiv", "freesolv", "lipophilicity", "eslo", use data_slit.py code to generate data.
```sh
python data_slit.py
```

For multiple task datasets, like "clintox","sider","tox21","toxcast", use "multitask_data_slit.py" code to generate data.
```sh
python multitask_data_split.py
```

And we put data demo files "bace" folder in "Datasets_demo", which are data with random scaffold splitting using different random seeds.

## Training
Before training codes, you need write the correct data files path in PyrMol/dataset_configs.json.

[And download Mol2Vec file from https://github.com/samoturk/mol2vec/blob/master/examples/models/model_300dim.pkl. Then put this file in same path with main_train.py.]: #

Run the code in PyrMol_demo:

```python
python main_train.py
```

## Models
You can save Model in your file path.


