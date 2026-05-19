# Interpretability evaluation of scRNA-seq VAEs (Vega, pmVAE, OntoVAE)

<p align="center">
  <img src="fig_models_architectures.png" alt="Vega, pmVAE, and OntoVAE model architectures" width="900"/>
</p>

This repository provides code, notebooks, and utilities to reproduce the **representation learning** and **interpretability** analyses described in the article. It supports three pathway-informed variational autoencoders:

| Model | Framework | Environment |
|-------|-----------|-------------|
| **Vega** (VEGA) | PyTorch | `vega` / `vega-gpu` |
| **pmVAE** | TensorFlow | `pmvae` |
| **OntoVAE** | cobra-ai | `ontovae` |

---

## Step 1 — Create conda environments

Three separate environments are required because each model depends on a different Python version and deep-learning stack. All environment files are in `environments/`.

### Vega (VEGA)

**CPU (Linux or Mac):**

```bash
conda env create -f environments/vega_env.yml
conda activate vega
```

**Apple Silicon Mac** (PyTorch 1.5.1 is not available for `osx-arm64`; use x86 via Rosetta):

```bash
bash environments/create_vega_env.sh cpu
# or manually:
CONDA_SUBDIR=osx-64 conda env create -f environments/vega_env.yml
conda activate vega
```

**GPU (Linux + NVIDIA only):**

```bash
conda env create -f environments/vega_env_gpu.yml
conda activate vega-gpu
```

Verify GPU: `python -c "import torch; print(torch.cuda.is_available())"`

### pmVAE

```bash
conda env create -f environments/pmvae_env.yml
conda activate pmvae
```

### OntoVAE

```bash
conda env create -f environments/ontovae_env.yml
conda activate ontovae
```

OntoVAE is built on [cobra-ai](https://github.com/hdsu-bioquant/cobra-ai), installed automatically via the YAML file.

### Register Jupyter kernels (recommended)

After creating each environment:

```bash
conda activate <env_name>
python -m ipykernel install --user --name <env_name> --display-name "Python (<env_name>)"
```

---

## Step 2 — Model source code (optional clone)

Pre-cloned copies are provided under `models_reproductibility/`. Authors who prefer to clone upstream repositories themselves can use:

| Model | Repository | Local path (if using this repo layout) |
|-------|------------|----------------------------------------|
| **Vega** | [LucasESBS/vega-reproducibility](https://github.com/LucasESBS/vega-reproducibility) | `models_reproductibility/vega-reproducibility/` |
| **pmVAE** | [ratschlab/pmvae](https://github.com/ratschlab/pmvae) | `models_reproductibility/pmvae/pmvae/` |
| **OntoVAE** (onto-vae) | [hdsu-bioquant/onto-vae](https://github.com/hdsu-bioquant/onto-vae) | `models_reproductibility/OntoVAE/onto-vae/` |
| **OntoVAE** (cobra-ai) | [hdsu-bioquant/cobra-ai](https://github.com/hdsu-bioquant/cobra-ai) | `models_reproductibility/OntoVAE/cobra-ai/` |

Example:

```bash
git clone https://github.com/LucasESBS/vega-reproducibility.git models_reproductibility/vega-reproducibility
git clone https://github.com/ratschlab/pmvae.git models_reproductibility/pmvae/pmvae
git clone https://github.com/hdsu-bioquant/onto-vae.git models_reproductibility/OntoVAE/onto-vae
git clone https://github.com/hdsu-bioquant/cobra-ai.git models_reproductibility/OntoVAE/cobra-ai
```

---

## Step 3 — Data and trained models

### Example training data (download required)

For the tutorial dataset **PBMC_8K**, download from [TISCH2](https://tisch.compbio.cn/) (or use your own copy) and place the files locally:

| File | Description |
|------|-------------|
| `PBMC_8K_expression.h5` | 10x expression matrix |
| `PBMC_8K_CellMetainfo_table.tsv` | Cell metadata (cell types) |

Notebooks read data from `datasets/tischdb/`. After cloning the repo, create that folder and add the files:

```bash
mkdir -p datasets/tischdb
# Copy or symlink your downloaded files, e.g.:
cp /path/to/PBMC_8K_expression.h5 datasets/tischdb/
cp /path/to/PBMC_8K_CellMetainfo_table.tsv datasets/tischdb/
```

Optional: keep a second copy under `data/` for your own organisation; notebooks use `datasets/tischdb/` by default.

For other TISCH datasets, use the same naming: `{dataset_name}_expression.h5` and `{dataset_name}_CellMetainfo_table.tsv`.

### Pre-trained models

The **Vega** checkpoint for PBMC_8K is available in the repository: `trained models/Vega/trained_vega_original_PBMC_8K.pt`.

**pmVAE** and **OntoVAE** weights are not included (file size limits on GitHub). Train them with the step 1 notebooks for each model.

### Outputs directory

Interpretability results, figures, and pathway description files are written under:

```text
outputs/
├── Vega/
├── pmVAE/
└── OntoVAE/
```
---

## Utilities overview

### `utils/utils_evaluation/`

Shared functions for **representation learning evaluation**:

| Module | Role |
|--------|------|
| `utils_evaluation_models.py` | Preprocessing, clustering (Louvain/Leiden), UMAP plots, cell-type **classification** (Random Forest, XGBoost), reconstruction metrics |
| `utils_prepare_data.py` | Data loading and preparation |
| `utils_reconstruction_evaluation.py` | Reconstruction quality (MSE, Pearson, etc.) |
| `utils_classification_emb.py` | Classification on latent embeddings |
| `utils_clustering_evaluation.py` | Clustering evaluation |
| `utils_load_files_embeddings.py` | Loading saved embeddings |
| `utils_results_visualization.py` | Aggregating and plotting benchmark results |
| `vega_utils.py`, `vega_training.py` | Vega-specific data access and training |
| `pmVAE_utils.py`, `pmVAE_training.py` | pmVAE-specific data access and training |
| `OntoVAE_utils.py`, `OntoVAE_training.py` | OntoVAE-specific data access and training |
| `vanilla_utils.py`, `vanilla_training_and_optimization.py` | Vanilla VAE baselines |

### `utils/utils_interpretability/`

Functions for the **interpretability framework** (pathway perturbations, scores, probabilities):

| Module | Role |
|--------|------|
| `utils_compute_scores.py`, `utils_compute_scores2.py` | Reduction scores, distance-based scores |
| `utils_occulation_tests_evaluation.py` | Pathway K.O. tests |
| `utils_enrichment_tests.py` | Enrichment-related analyses |
| `utils_vega_attribution_scores.py` | Vega attribution (step 5) |
| `utils_OntoVAE_attribution_scores.py` | OntoVAE attribution (step 5) |

**Model-specific perturbation code** (pathway knock-out in input space):

| Model | Module |
|-------|--------|
| Vega | `utils_vega_perturbation.py` |
| pmVAE | `utils_pmVAE_perturbation.py` |
| OntoVAE | `utils_OntoVAE_perturbation.py` |

Shared scoring and probability logic is reused across models; only the perturbation forward pass differs per architecture.

---

## Notebooks workflow (steps 1–6)

Notebooks are organized **per model** under:

```text
notebooks/review VAEs/other datasets/<model>/
├── representation learning/     # Training, cross-validation, optimization
└── interpretability evaluation/ # Steps 1–6 of the interpretability pipeline
```

File names include **`step1` … `step6`** to match the article. Run them **in order** for a full reproduction.

### Interpretability pipeline (all models)

| Step | Purpose | Vega | pmVAE | OntoVAE |
|------|---------|------|-------|---------|
| **1** | Train original model (or load checkpoint) | `train_vega_original_step1.ipynb` | `train_pmVAE_original_setps1&2.ipynb` | `train_OntoVAE_original_perturbationssetp1&2.ipynb` |
| **2** | Generate pathway perturbations (embeddings / reconstructions) | `vega_get_pathway_perturbations_step2.ipynb` | `pmVAE_get_perturbations_step2.ipynb` | `OntoVAE_compute_perturbations_step2.ipynb` |
| **3** | Compute reduction scores | `vega_compute_reduction_scores_step3.ipynb` | `pmVAE_compute_reduction_scores_step3.ipynb` | `OntoVAE_compute_reduction_scores_step3.ipynb` |
| **4** | Compute pathway impact probabilities | `vega_compute_probas_step4.ipynb` | `pmVAE_compute_probas_step4.ipynb` | `OntoVAE_compute_probas_step4.ipynb` |
| **5** | Attribution / gene-level scores (where applicable) | `vega_compute_attribution_scores_step5.ipynb` | `pmVAE_gsea_compute_scores_step5.ipynb` | `OntoVAE_compute_attributions_step5.ipynb` |
| **6** | Correlation / GSEA / summary scores | `vega_compute_corr_scores_step6.ipynb`, `vega_gsea_compute_score_step6.ipynb` | `pmVAE_compute_corr_scores_step6.ipynb` | `OntoVAE_compute_corr_scores_step7.ipynb`, `OntoVAE_compute_gsea_scores_step6.ipynb` |

**Random perturbation controls** (negative controls) live in `random perturbations/` or `random_perturbation/` subfolders with matching step numbers.

**Representation learning** (optional, for training from scratch or benchmarks):

- Vega: `notebooks/.../vega/representation learning/`
- pmVAE: `pmVAE_kfold_training.ipynb`, `optimization_pmVAE_tisch.ipynb`, `multi_training_pmVAE.ipynb`, etc.
- OntoVAE: `OntoVAE_kfold_cross_validation.ipynb`, `tisch_OntoVAE_reproduction.ipynb`, etc.

### Before running notebooks

1. Activate the correct conda environment for the model.
2. Open the notebook and set `name_dataset` (e.g. `PBMC_8K`) and paths if needed.
3. Ensure `REPO_ROOT` resolves correctly (notebooks use `Path("../../../../..").resolve()` from interpretability folders; adjust depth if you move notebooks).
4. Confirm `datasets/tischdb/` contains the required `.h5` and `.tsv` files.

---

## Running a quick test

Minimal check with **Vega** on **Linux with GPU** (PBMC_8K interpretability). Vega is a good default: its checkpoint is in the repository, so you can start from step 2.

```bash
# 1. Environment (GPU)
conda env create -f environments/vega_env_gpu.yml
conda activate vega-gpu
python -c "import torch; print(torch.cuda.is_available())"

# 2. Data (download PBMC_8K from TISCH2 first — see Step 3)
mkdir -p datasets/tischdb
cp /path/to/PBMC_8K_expression.h5 datasets/tischdb/
cp /path/to/PBMC_8K_CellMetainfo_table.tsv datasets/tischdb/

# 3. Outputs
mkdir -p outputs/Vega

# 4. Open notebooks (vega-gpu kernel), set name_dataset = "PBMC_8K"
#    Checkpoint: trained models/Vega/trained_vega_original_PBMC_8K.pt
#    Run from step 2: vega_get_pathway_perturbations_step2.ipynb → step 3, 4, ...
```

On CPU only, use `vega_env.yml` and `conda activate vega` instead.

---

## Kernel / package mismatch

Each model notebook must run in its own conda environment (`vega`, `pmvae`, or `ontovae`). Mixing environments will cause import or CUDA errors.

---

## Citation

If you use this code, please cite the associated article and the original model publications (Vega, pmVAE, OntoVAE / cobra-ai).

## License

See upstream repositories for model-specific licenses. Code in this repository is provided for reproducibility of the interpretability evaluation study.
