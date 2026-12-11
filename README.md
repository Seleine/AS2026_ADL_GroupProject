# AS2026 ADL Group Project

> **[One-sentence summary: what problem does this project tackle, and with which approach?]**

This repository contains the code and trained model weights for our group project for Applied Deep Learning (ADL), Autumn Semester 2026.

## Table of Contents

- [Overview](#overview)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [Usage](#usage)
- [Results](#results)
- [Team](#team)
- [Acknowledgements](#acknowledgements)

## Overview

**[Describe the task, the dataset, and the model(s) used. Two or three short paragraphs are usually enough.]**

- **Task:** [for example, image classification, text generation, or segmentation]
- **Dataset:** [name, source, and a link]
- **Model(s):** [architecture, pretrained backbone, and so on]
- **Key idea:** [what makes your approach different or interesting]

## Repository Structure

```
AS2026_ADL_GroupProject/
├── src/          # Source code (models, training, evaluation, utilities)
├── weights/      # Trained model weights / checkpoints
├── .gitignore
└── README.md
```

## Getting Started

### Prerequisites

- Python [3.x]
- [PyTorch / TensorFlow / other framework] [version]
- [A CUDA-capable GPU is recommended, but not required]

### Installation

```bash
git clone https://github.com/Seleine/AS2026_ADL_GroupProject.git
cd AS2026_ADL_GroupProject

# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt  # [add a requirements.txt if one does not exist]
```

### Data

[Explain where to download the dataset, where to place it, and any preprocessing required.]

## Usage

### Training

```bash
python src/train.py [--arguments]
```

### Evaluation

```bash
python src/evaluate.py --weights weights/[checkpoint_name]
```

### Inference

```bash
python src/predict.py --weights weights/[checkpoint_name] --input [path]
```

> **Note:** Replace the script names and arguments above with those actually used in `src/`.

## Results

| Model      | Metric 1 | Metric 2 | Notes |
| ---------- | -------- | -------- | ----- |
| Baseline   | –        | –        |       |
| Our model  | –        | –        |       |

[Add key figures, sample outputs, or a link to the project report.]

## Team

| Name   | Contribution |
| ------ | ------------ |
| [Name] | [Role]       |
| [Name] | [Role]       |
| [Name] | [Role]       |

## Acknowledgements

- [Course, instructors, and supervisors]
- [Datasets, papers, pretrained models, and open-source libraries used]

## Licence

[Choose a licence, for example MIT, or state that the code is for coursework purposes only.]
