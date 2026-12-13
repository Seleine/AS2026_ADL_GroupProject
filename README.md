# AS2026 ADL Group Project

> **This repository contains the code for our group project for Applied Deep Learning (ADL), Autumn Semester 2026. We used a fine-tune pretrained model ([FLAIR](https://ignf.github.io/FLAIR/FLAIR1/flair_1.html)) to do a binary classification of impervious and pervious surfaces for Zurich. People within the organisation ZHAW can look at the [presentation](https://zhaw-my.sharepoint.com/:b:/g/personal/leporsel_students_zhaw_ch/cQo10gVkXtRzRrdB1pdCZa_CEgUDbmbmzew-xhCiB1AObqZR7g).**

## Table of Contents

- [Overview](#overview)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [Usage](#usage)
- [Results](#results)
- [Team](#team)
- [Acknowledgements](#acknowledgements)

## Overview

- **Task:** Image classification and segmentation.
- **Dataset:** See [Acknowledgements](#acknowledgements)
- **Pretrained Model:**
  - U-Net architecture with ResNet34 encoder backbone
  - Trained on aerial images of France
  - Output: 19 categories
- **Fine-tuning:**
  - Unfreezed layers: 2
  - Output: 2 categories (impervious / pervious)

## Repository Structure

```
AS2026_ADL_GroupProject/
├── src/                                    # Numbered notebooks, run in order (see Usage)
│   ├── figures/                            # Figures for README
│   ├── 01_setup_and_data_check.ipynb       # Band statistics, FLAIR normalisation, spatial layout of the splits
│   ├── 02_benchmark_rule_based.ipynb       # Rule-based baseline
│   ├── 03_benchmark_flair_zero_shot.ipynb  # Pre-trained FLAIR model without fine-tuning
│   ├── 04_hyperparameter_tuning.ipynb      # Learning-rate and unfreezing search
│   ├── 05_training_flair_Zurich.ipynb      # Two-stage fine-tuning on the Zurich data
│   ├── 06_input_ablation.ipynb             # Comparison of input-channel configurations
│   ├── 07_test_evaluation.ipynb            # Final evaluation on the held-out test split
│   ├── 08_probabilistic_head.ipynb         # Probabilistic output head
│   ├── build_unet.py                       # Build UNet model
│   ├── config.py                           # Configurations
│   ├── data.py                             # Prepare training data
│   ├── environment.py                      # GPU check
│   ├── loader.py                           # Data loader
│   ├── set_seed.py                         # Seed for reproducibility
│   └── train.py                            # Train data
├── weights/                                # Pre-trained FLAIR-INC checkpoint (downloaded on first run)
├── data/                                   # Gitignored: dataset
│   └── extracted/
│       ├── calibration/
│       ├── test/
│       ├── train/
│       └── validation/
├── runs/                                   # Gitignored: checkpoints, training histories, and run summaries
├── .gitignore
├── pyproject.toml                          # Project metadata and dependencies
└── README.md
```

## Getting Started

### Prerequisites

- Python >=3.14
- PyTorch >= 2.15.0
- A CUDA-capable GPU is necessary for training

### Installation

```bash
git clone https://github.com/Seleine/AS2026_ADL_GroupProject.git
cd AS2026_ADL_GroupProject

# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate

# Install the project and its dependencies from pyproject.toml
pip install -e .
```

### Data

The data download and preparation is described in the following GitHub repository: https://github.com/eszoe/impervious-surface-mapping.
Data must be saved in the `data/extracted/` folder (see [Repository Structure](#repository-structure)).

## Usage

The analysis is organised as numbered notebooks in `src/`. Run them in order, because later notebooks depend on the data and outputs of earlier ones.


| Notebook | Purpose |
|---|---|
| `01_setup_and_data_check.ipynb` | Computes band statistics and the FLAIR normalisation, and shows the spatial layout of the splits |
| `02_benchmark_rule_based.ipynb` | Rule-based baseline for impervious-surface segmentation |
| `03_benchmark_flair_zero_shot.ipynb` | Evaluates the pre-trained FLAIR model without fine-tuning |
| `04_hyperparameter_tuning.ipynb` | Searches learning rates and unfreezing settings |
| `05_training_flair_Zurich.ipynb` | Two-stage fine-tuning of the FLAIR U-Net on the Zurich data |
| `06_input_ablation.ipynb` | Compares input-channel configurations |
| `07_test_evaluation.ipynb` | Final evaluation on the held-out test split |
| `08_probabilistic_head.ipynb` | Extends the model with a probabilistic output head |

Training runs are written to `runs/` (gitignored), including the best and last checkpoints, the training history, and a run summary.

## Results

Models are evaluated with the Intersection over Union (IoU), also known as the Jaccard index, computed for the impervious class:

$$
\mathrm{IoU} = \frac{|U \cap V|}{|U \cup V|} = \frac{TP}{TP + FP + FN}
$$

- $U$ is the set of pixels predicted as impervious,
- $V$ is the set of pixels labelled as impervious in the reference,
- $TP$ (true positives) is the number of pixels correctly predicted as impervious,
- $FP$ (false positives) is the number of pixels wrongly predicted as impervious,
- $FN$ (false negatives) is the number of impervious pixels the model missed.

The counts are summed over all pixels of a split before the ratio is taken, rather than averaging per-tile scores. Pixels without a valid label are ignored.

| Model      | IoU |
| ---------- | -------- |
| NDVI rule   | 0.5769 |
| FLAIR zero-shot  | 0.8135  |
| Fine-tuned: default  | 0.8662  |
| Fine-tuned: tuned | 0.8675 |
| Ablation: RGB | 0.8584 |
| Ablation: RGBI| 0.8573 |
| Probabilistic| 0.8672 |

<p align="center">
  <img src="src/figures/output1.png" alt="[Describe what the figure shows]" width="600">
  <br>
  <em>Figure 1: Intersection over Union (IoU) per method. Red is the final model. Source: 07_test_evaluation.</em>
</p>

<p align="center">
  <img src="src/figures/output3.png" alt="[Describe what the figure shows]" width="600">
  <br>
  <em>Figure 2: Four random test tiles (fixed seed), predicted by the two benchmarks and the final model. Source: 07_test_evaluation.</em>
</p>

## Team

| Name   | Role |
| ------ | ------------ |
| [Selina Lepori](https://github.com/Seleine) | Student      |
| [Jitka Rantanen](https://github.com/JitkaRantanen)| Student     |
| [Edina Szocsik](https://github.com/eszoe)| Student      |

## Acknowledgements

- **Pre-trained model:** [FLAIR-INC_rgbie_15cl_resnet34-unet](https://huggingface.co/IGNF/FLAIR-INC_rgbie_15cl_resnet34-unet), released by IGN under the Etalab 2.0 licence. The original model was trained using HPC/AI resources from GENCI-IDRIS.
- **Data:** Canton of Zurich geodata, accessed via the [GIS-Browser of the Canton of Zurich](https://geo.zh.ch/maps):
  - Orthophoto (winter imagery): [Orthofoto](https://geo.zh.ch/maps?x=2683592&y=1247190&scale=16000&basemap=arelkbackgroundzh&topics=OrthoWinterZH)
  - Digital Surface Model (Digitales Oberflächenmodell): [DSM](https://geo.zh.ch/maps?x=2683592&y=1247190&scale=16000&basemap=arelkbackgroundzh&topics=Lidar2022ZH)
  - Digital Terrain Model: [DTM](https://geo.zh.ch/s/c897b47c-fe54-4f90-89df-1644fa4e2ff8)
  - Cadastral survey (Amtliche Vermessung): [Amtliche Vermessung](https://geo.zh.ch/maps?x=2683592&y=1247190&scale=16000&basemap=arelkbackgroundzh&topics=AVfarbigZH)
- **Methodology and dataset:** Garioud, A., Peillet, S., Bookjans, E., Giordano, S., and Wattrelos, B. (2022). *FLAIR #1: semantic segmentation and domain adaptation dataset.* arXiv:2211.12979.
- **Libraries:** [PyTorch](https://pytorch.org), [segmentation-models-pytorch](https://github.com/qubvel-org/segmentation_models.pytorch), [pandas](https://pandas.pydata.org), and [others from pyproject.toml].

## Licence

The code in this repository is released under the [MIT Licence](LICENSE).

The pre-trained FLAIR-INC weights are released by IGN under the Etalab 2.0 licence, and the Canton of Zurich geodata is subject to its own terms of use (see Acknowledgements). Neither is covered by the MIT licence.

## Use of AI tools

We used AI assistants (Claude) in three ways during this project: for inspiration, such as ideas for structuring the experiments and the README, for debugging, to help us understand why code did not work, and for writing support, such as drafting and editing documentation and text. All code, experiments, results, and written conclusions were checked, run, and understood by the team, and we take responsibility for the final content.
