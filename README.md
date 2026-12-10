# Neural FCA — Pima Indians Diabetes
OSDA Big Homework

Authors: 
 - Yurov Pavel 
 - Kuznetsov George

This repository contains experiments with **Neural Formal Concept Analysis (Neural FCA)** for binary classification. The main experiments use the Pima Indians Diabetes dataset.

The project is notebook-based. The notebooks document the development process: data binarization, formal concept construction, concept selection, Neural FCA architecture experiments, cross-validation, final model comparison, and model interpretation.

## Repository structure


```text
NeuralFCA/
├── README.md
├── .gitignore
├── requirements.txt
│
├── data/
│   ├── raw/                          # source datasets 
│   ├── processed/                    # generated binary contexts and metadata
│   └── splits/                       # fixed Train/Test and CV split manifests
│
├── notebooks/
│   ├── 00_neural_fca_pipeline.ipynb
│   ├── 01_eda_pima.ipynb
│   ├── 02_preprocessing_and_binarization.ipynb
│   ├── 03_binary_threshold_experiments.ipynb
│   ├── 04_baseline_experiments.ipynb
│   ├── 05_fca_concept_mining.ipynb
│   ├── 06_fca_classical_AND.ipynb
│   ├── 07_fca_disjunctive_OR.ipynb
│   ├── 08_fca_comparison_AND_OR.ipynb
│   ├── 09_fca_concept_mlp_training.ipynb
│   ├── 10_fca_evaluation_metrics_comparison_with_activation_diagnostics.ipynb
│   ├── 11_neural_fca_graph_AND.ipynb
│   ├── 12_neural_fca_all_selections_AND.ipynb
│   ├── 13_neural_fca_all_selections_all_activations_AND.ipynb
│   ├── 14_neural_fca_OR_metric_selection_top25.ipynb
│   ├── 15_neural_fca_AND_OR_hybrid_metric_selection.ipynb 
│   ├── 16_neural_fca_N_top_search_3models.ipynb
│   ├── 18_neural_fca_or_visualization.ipynb
│   └── 19_neural_fca_hybrid_visualization.ipynb
│
├── outputs/                          # generated results, tables, visualizations (for more info look in the specific notebooks for details)
│   ├── fca/
│   ├── figures/
│   └── german_fca/
├── scr/
│   ├── data.py
│   └── download_data.py              # download dataset script if missing
│
└── reports/                          # final report and presentation
```

## Notebook guide

### Binarization

| Notebook | Role in the project |
|---|---|
|00_neural_fca_pipeline.ipynb|full pipeline from EDA, binarization, building concept lattice, selecting N-top concepts, fitting data on 3-fold cv and finally visualization and interpreting desicions|
|01_eda_pima.ipynb|Download dataset and analyse its content|
|02_preprocessing_and_binarization.ipynb|Missing data handling and Binarization|
|03_binary_threshold_experiments.ipynb|Binary threshold experiments|
|04_baseline_experiments.ipynb|Baseline classification experiments|
|05_fca_concept_mining.ipynb| attemp to extract concepts from our data|
|06_fca_classical_AND.ipynb|Build `AND` formal concept lattice on small part of dataset|
|07_fca_disjunctive_OR.ipynb|Build `OR` formal concept lattice on small part of dataset|
|08_fca_comparison_AND_OR.ipynb|comparison of concepts of different lattices|
|09_fca_concept_mlp_training.ipynb|comparison of different metrices for selecting N-Top concepts from corresponding lattice (`fitting the models`)|
|10_fca_evaluation_metrics_comparison_with_activation_diagnostics.ipynb|comparison of different metrices for selecting N-Top concepts from corresponding lattice (`calculating metrics and visualization`)|
|11_neural_fca_graph_AND.ipynb|comparison of different activation functions for neural FCA (`AND`)|
|12_neural_fca_all_selections_AND.ipynb|comparison of different N-Top concept strategies for neural FCA (`AND`)|
|13_neural_fca_all_selections_all_activations_AND.ipynb|comparison of different activation functions and different N-Top concept strategies simultaneously for neural FCA (`AND`) (experiment from notebook 11 and 12 together)|
|14_neural_fca_OR_metric_selection_top25.ipynb|Compasison of different N-top concept selection metrics for neural FCA (`OR`)|
|15_neural_fca_AND_OR_hybrid_metric_selection.ipynb|comparison of different weight initialization methods and N-Top concept selection metrics for neural FCA (`AND`, `OR` and `HYBRID`)|
|16_neural_fca_N_top_search_3models.ipynb|search of optimal N for neural FCA (`AND`, `OR` and `HYBRID`)|
|18_neural_fca_or_visualization.ipynb|additional visualization|
|19_neural_fca_hybrid_visualization.ipynb|additional visualization|



