# NetMedGPT - A network medicine foundation model for extensive disease mechanism mining and drug repurposing

## Overview
NetMedGPT is a transformer-based foundation model for network medicine that enables unified, zero-shot inference over large-scale biomedical knowledge graphs. The model learns contextualized representations of biomedical entities and relations via **masked token prediction on graph-derived sequences**.

Without task-specific retraining, NetMedGPT supports multiple biomedical inference tasks, including:
- Drug–disease indication prediction
- Drug–disease Contraindication prediction  
- Drug–target interaction prediction  
- Adverse drug reaction (ADR) prediction  
- Drug–disease Off-label use prediction 

In addition, NetMedGPT enables **scalable drug repurposing** and **generation of biologically plausible subnetworks**.
It also includes an **interactive chatbot** that accepts free-text user queries, converts them into model-compatible pseudo-sentences, and returns ranked predictions.

<img width="2539" height="3235" alt="figure1_NetMedGPT_overview" src="https://github.com/user-attachments/assets/8c863158-8438-4862-a941-6b0b12a330ed" />

---

## Installation

### 1. Environment setup

Clone the repository:

```bash
git clone https://github.com/faren-f/NetMedGPT.git
cd NetMedGPT
```

#### Option A: conda

```bash
conda env create -f environment.yml
conda activate netmedgpt
pip install -e . --no-deps
```

#### Option B: pip

```bash
conda create -n netmedgpt python=3.10
conda activate netmedgpt

python -m pip install -U pip
pip install -r requirements.txt
pip install -e . --no-deps
```

### 2. Data download

Download the `data/` directory (56 GB) from
<https://cloud.uni-hamburg.de/s/kWoJoGQA8RWW2bL>, or from the command line:

```bash
wget --content-disposition "https://cloud.uni-hamburg.de/s/kWoJoGQA8RWW2bL/download"
unzip data.zip
rm data.zip
```

After downloading, place the extracted `data/` directory in the root of the NetMedGPT repository.

---

## Training and Evaluation Settings

NetMedGPT is assessed under three evaluation strategies:

- **Random link split** — edges are randomly partitioned into train/val/test sets. Used for the main benchmarks across 5 random seeds.
- **Zero-shot split** — diseases in the test set are held out entirely from training, so the model never sees any drug-disease edge involving those diseases during training.
- **Disease area split** — all edges belonging to a specific disease area (e.g., cardiovascular) are held out as the test set, while all remaining edges are used for training.

For the random link split and zero-shot split, edges (or disease nodes) are partitioned into **90% train / 5% validation / 5% test**, following the original [TxGNN](https://github.com/mims-harvard/TxGNN) splits exactly to ensure a fair comparison with baseline methods. For the disease-area split, all drug–disease links belonging to a given disease area are removed entirely from training and validation and used exclusively for testing.

### Reproducibility

All random seeds and determinism settings are centralized in `config.py`. The following settings are applied automatically at startup when running `train.py`:

| Setting | Value | Description |
|---|---|---|
| `seed` | CLI `--seed` arg | Controls all random number generators |
| `cudnn.deterministic` | `True` | Forces cuDNN to use deterministic algorithms |
| `cudnn.benchmark` | `False` | Disables cuDNN auto-tuning for reproducibility |
| DataLoader worker seed | derived from `seed` | Ensures deterministic data loading |

### Data leakage prevention

Node2vec random walks — which form the training sequences — are generated **exclusively on training edges**. Val and test edges are fully excluded from walk generation and are only used at evaluation time. Negative samples for val/test are drawn from the full KG but filtered to exclude all known positive edges, preventing false negatives.

Supported disease areas:
- adrenal_gland  
- anemia  
- autoimmune  
- cardiovascular  
- cell_proliferation  
- diabetes  
- mental_health  
- metabolic_disorder  
- neurodegenerative  

---

### Training

The training script is executed from the command line using `train.py`.


#### Command

python train.py [arguments]


#### Arguments

- *--gpu*  
  GPU device ID  
  **Type:** int  
  **Default:** `0`

- *--seed*  
  Random seed for reproducibility  
  **Type:** int  
  **Default:** `1`

- *--inference*  
  Inference or data split strategy  
  **Type:** string  
  **Default:** `random_link_split`  

  **Allowed values:**
  - random_link_split
  - zero_shot_split
  - adrenal_gland
  - anemia
  - autoimmune
  - cardiovascular
  - cell_proliferation
  - diabetes
  - mental_health
  - metabolic_disorder
  - neurodigenerative

#### Example
```
python train.py --gpu 1 --seed 1 --inference cardiovascular
```

#### Output

Model checkpoints are saved to `data/model_checkpoints/` during training and can be reloaded for inference and post-hoc analysis.

---

## Inference

> **Note:** Inference scripts require a trained model checkpoint. Place the checkpoint folder inside `data/model_checkpoints/` before running any inference script.

### Drug repurposing inference

Drug repurposing inference proritizes candidate drugs for a given set of disease nodes.  
The drug repurposing inference script is executed from the command line using `inference_drug_repurposing.py` and produces ranked predictions with confidence scores.

#### Command
python inference_drug_repurposing.py [arguments]


#### Arguments

- *--gpu*  
  GPU device ID  
  **Type:** int  
  **Default:** `0`

- *--head_csv*  
  Path to a CSV file containing disease node indices (one column `head_index`; example: `data/example_diseases.csv`)  
  **Type:** string  
  **Required:** yes

- *--batch_size*  
  Batch size for inference.  
  Must be smaller than the number of provided disease nodes.  
  **Type:** int  
  **Default:** `1`

- *--N_top*  
  Number of top-ranked drug node predictions returned per disease node  
  **Type:** int  
  **Default:** `20`

#### Note

- The CSV file provided via *--head_csv* must contain valid node indices consistent with the knowledge graph.

### Multi-task inference

Multi-task inference enables prediction across various biomedical relations supported by the knowledge graph (e.g., indication, drug–target, drug–ADR, drug–disease, contraindications).  
The multi-task inference script is executed from the command line using `inference_multi_task.py` and produces ranked predictions for tail nodes.


#### Command

python inference_multi_task.py [arguments]


#### Arguments

- *--gpu*  
  GPU device ID  
  **Type:** int  
  **Default:** `0`

- *--head_csv*  
  Path to a CSV file containing head node indices (one column `head_index`; example: `data/example_diseases.csv`)  
  **Type:** string  
  **Required:** yes

- *--head_type*  
  Type of the head nodes  
  **Type:** string  
  **Default:** `drug`

- *--tail_type*  
  Type of the tail nodes to be predicted  
  **Type:** string  
  **Default:** `gene/protein`

- *--relation_type*  
  Relation type between head and tail nodes  
  **Type:** string  
  **Default:** `drug_protein`

- *--N_top*  
  Number of top-ranked tail node predictions returned per head node  
  **Type:** int  
  **Default:** `20`

- *--batch_size*  
  Batch size for inference.  
  Must be smaller than the number of provided head nodes.  
  **Type:** int  
  **Default:** `1`

#### Example
```
python inference_multi_task.py \
  --gpu 0 \
  --head_csv data/example_diseases.csv \
  --head_type disease \
  --tail_type drug \
  --relation_type contraindication \
  --N_top 20 \
  --batch_size 1
```

#### Notes

- The values of *--head_type*, *--tail_type*, and *--relation_type* must be consistent with the knowledge graph.
- The CSV file provided via *--head_csv* must contain valid node indices.

---

## Subnetwork Generation

Subnetwork generation enables context-specific interpretation by extracting informative subnetworks conditioned on a given query node and relation type.  
The generated subnetworks highlight biologically and pharmacologically relevant connections learned by NetMedGPT.
The subnetwork generation script is executed from the command line using `subnetwork_generator.py`. 


#### Command

python subnetwork_generator.py [arguments]


#### Arguments

- *--gpu*  
  GPU device ID  
  **Type:** int  
  **Default:** `0`

- *--head_index*  
  Node index of the head entity  
  **Type:** int or list of int  
  **Default:** `[14016]`

- *--tail_index*  
  Node index of one specific tail entity; the top-ranked prediction is then not used  
  **Type:** int  
  **Default:** `None`

- *--head_type*  
  Type of the head node  
  **Type:** string  
  **Default:** `disease`

- *--tail_type*  
  Type of the tail nodes used to construct the subnetwork  
  **Type:** string  
  **Default:** `drug`

- *--relation_type*  
  Relation type guiding subnetwork extraction  
  **Type:** string  
  **Default:** `indication`

- *--frequency*  
  Confidence of the subnetwork: minimum share of the sampled paths in which a node has to occur  
  **Type:** float or list of float  
  **Default:** `[0.10]`

- *--N_top*  
  Number of top-ranked tail nodes used to build the subnetwork  
  **Type:** int  
  **Default:** `100`

- *--N_metapath*  
  Number of sampled paths per direction  
  **Type:** int  
  **Default:** `250`

- *--temperature*  
  Sampling temperature  
  **Type:** float  
  **Default:** `1.0`

- *--lp_threshold*  
  Minimum link-prediction score of a predicted tail node  
  **Type:** float  
  **Default:** `0.8`

- *--connect_isolated*  
  Also keep the strongest edge of a retained node that has no connection to another retained node  
  **Type:** flag

- *--output_dir*  
  Folder for the subnetwork files, one subfolder per confidence  
  **Type:** string  
  **Default:** `data/user_response/subnetworks`


#### Example
```
python subnetwork_generator.py --gpu 0 --head_index 14016 --frequency 0.10
```

#### Notes
- The *--head_index* must correspond to valid node indices in the knowledge graph.
- The combination of *--head_type*, *--tail_type*, and *--relation_type* must be consistent with the knowledge graph.
- The output subnetwork can be used for downstream visualization and mechanistic analysis.

## Reproducing the Figures

The notebook `reproduce_plots/reproduce_plots.ipynb` redraws the figures of the paper.
Run it from the `reproduce_plots/` folder.

It reads the result tables from `data/results/` (part of the data download) and writes the
figures as PDF to `reproduce_plots/results/<scenario>/`.

---

#### Citation
If you use  **NetMedGPT** in your research, please cite our work:

Firoozbakht, F. et al. NetMedGPT - A network medicine foundation model for extensive disease mechanism mining and drug repurposing. bioRxiv (2026) doi:10.64898/2026.01.04.697552.

```
@article{NetMedGPT,
  author  = {Firoozbakht, Farzaneh and Suwer, Simon and Elkjaer, Maria Louise and Handy, Diane E. and Maier, Andreas and Li, Jane and Lancashire, Lee and Loscalzo, Josep and Baumbach, Jan},
  title   = {NetMedGPT - A Network Medicine Foundation Model for Extensive Disease Mechanism Mining and Drug Repurposing},
  journal = {bioRxiv},
  year    = {2026},
  month   = {01},
  doi     = {10.64898/2026.01.04.697552},
}
```
