# scExpressor

scExpressor is a large-scale unified multimodal framework pretrained on paired human single-cell RNA–protein data. scExpressor predicts cell-surface protein abundance from transcriptomic profiles, expands existing CITE-seq panels by using the measured proteins in the same cell as cell-specific context, and recovers under-detected low-abundance proteins within measured panels.

An extensible version further combines projected SaProt sequence–structure embeddings with learnable embeddings, allowing proteins not measured during pretraining to be incorporated. We further developed scExpressor (spatial), a spatially informed extension for cell-surface protein prediction from spatial transcriptomic profiles.

## Pretraining data

The two pretraining collections comprise approximately **2.6 million** and **3.3 million** **human cells**, all with paired RNA–protein measurements.

![Tissue composition of the scExpressor 2.6M and 3.3M pretraining collections](figures/scexpressor_data.png)

## Model architecture

scExpressor encodes genes and proteins in separate Gene and Protein Modules and links them through a Cross-Modality Module.

![scExpressor Gene Module, Protein Module, and cross-attention architecture](figures/scexpressor_architecture.png)

The **extensible-vocabulary version** uses a pretrained projection layer to map SaProt sequence–structure embeddings into the model's protein embedding space, allowing proteins outside the original vocabulary to be added. **scExpressor (spatial)** builds on this version and aggregates information from neighboring spots before protein decoding.

## Applications

- **RNA-only surface-protein prediction** uses query RNA to estimate protein abundance in zero-shot or reference-fine-tuned settings.
- **Partial-panel protein expansion** uses RNA and the measured ADT panel to predict additional proteins in the same cells.
- **Recovery of under-detected proteins** estimates selected zero-valued ADT entries using RNA and observed values from the measured panel.
- **Perturbation-response protein prediction** estimates protein responses from perturbed RNA profiles.
- **Attention-based analysis** uses protein self-attention to nominate candidate protein–protein associations and gene–protein cross-attention for gene-set analysis and functional enrichment.
- **Cell clustering and classification** use predicted protein abundances and cell embeddings, respectively.

![scExpressor applications for protein prediction, attention analysis, and cell clustering](figures/scexpressor_downstreams.png)

## Installation

### Create the Conda environment

Run the commands from the repository root. The base environment includes the dependencies for preprocessing and the example notebooks. [Base environment file](environment/environment.yml)

```bash
conda env create -f environment/environment.yml
conda activate scExpressor
```

### Install PyTorch and FlashAttention

We tested on Linux x86-64 with an **NVIDIA RTX PRO 6000 Blackwell Server Edition**, Python 3.10.18, PyTorch 2.8.0 with CUDA 12.8 and the C++11 ABI enabled, and FlashAttention 2.8.3.

The full package inventory from the benchmark server is available for reference. Use the base environment above to install. [Server environment snapshot](environment/tested-linux-64.yml)

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install 'https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3%2Bcu12torch2.8cxx11abiTRUE-cp310-cp310-linux_x86_64.whl'
```

For a different setup, select a PyTorch build that supports your GPU. Choose a FlashAttention release that supports your GPU and a wheel that matches your platform, Python, PyTorch, CUDA, and C++ ABI. [PyTorch builds](https://pytorch.org/get-started/previous-versions/) · [FlashAttention releases](https://github.com/Dao-AILab/flash-attention/releases)

### Install the scGPT tokenizer

scExpressor uses the scGPT tokenizer. scGPT 0.2.1 declares an older PyTorch version and depends on TorchText. The included patch replaces the tokenizer's TorchText vocabulary with a Python implementation compatible with the tested PyTorch stack. [scGPT 0.2.1](https://pypi.org/project/scgpt/0.2.1/)

```bash
python -m pip install --no-deps scgpt==0.2.1
scgpt_site=$(python -c 'from importlib.metadata import distribution; print(distribution("scgpt").locate_file(""))')
patch -d "$scgpt_site" -p1 < environment/scgpt-torch28.patch
```

Verify that the tokenizer and FlashAttention load and that PyTorch detects the GPU.

```bash
python -c 'import torch, flash_attn; from scgpt.tokenizer import GeneVocab; print(torch.cuda.get_device_name(), torch.__version__, flash_attn.__version__)'
```

scGPT 0.2.1 may warn that `flash_attn is not installed` when it checks for its legacy FlashAttention API. scExpressor uses the FlashAttention 2 API.

## Workflow guides
- [RNA-only surface-protein prediction](rna_only_surface_protein_prediction/README.md) covers zero-shot prediction and reference-based fine-tuning.
- [Partial-panel protein expansion](downstream/feature_expansion/README.md)
- [Recovery of under-detected proteins](downstream/missing_imputation/README.md)
- [Perturbation-response protein prediction](downstream/perturbation/README.md)
- [Extensible scExpressor and scExpressor (spatial)](extensible/README.md)

## Reproducibility

Find the notebooks, supporting files, and data links for reproducing the paper figures in the [scExpressor figure reproduction repository](https://github.com/Smeiz123/scExpressor_repro).
