# MedVision AI
### Explainable and Uncertainty-Aware Chest X-Ray Analysis

MedVision AI is a deep learning-based medical image analysis project focused on chest X-ray classification, explainability, and prediction reliability.

The current baseline uses transfer learning with a pretrained ResNet18 model to classify chest X-ray images into NORMAL and PNEUMONIA categories.

The project is being developed toward a research-oriented screening prototype that explores not only what the model predicts, but also how reliable and interpretable its predictions are.

## Current Implementation

- Chest X-ray dataset exploration and visualization
- Image preprocessing and normalization using PyTorch
- Custom dataset and DataLoader pipeline
- Transfer learning with pretrained ResNet18
- GPU-accelerated training using CUDA
- Class-weighted loss to account for class imbalance
- Validation-based best model checkpoint selection
- Training history and performance metric tracking

## Baseline Model

| Property | Value |
|---|---|
| Architecture | ResNet18 |
| Learning approach | Transfer Learning |
| Input size | 224 × 224 |
| Output classes | NORMAL, PNEUMONIA |
| Framework | PyTorch |
| Hardware | NVIDIA GPU with CUDA |
| Best validation F1 | 96.67% |

*The reported result is from the current validation experiment, not the final held-out test evaluation.*

## Planned Research Extensions

- Explainable predictions using Grad-CAM and alternative attribution methods
- Quantitative evaluation of explanation localization against radiologist annotations
- Uncertainty-aware prediction and human-review flags
- Cross-dataset generalization and robustness analysis
- Shortcut learning investigation
- Interactive Streamlit application for image inference and visualization

## Technology Stack

Python · PyTorch · Torchvision · NumPy · Pandas · Scikit-learn · Matplotlib · Streamlit

## Dataset

Chest X-Ray Images (Pneumonia) dataset from Kaggle:

https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

The dataset contains pediatric chest X-ray images organized into NORMAL and PNEUMONIA classes.

## Project Structure

```text
MedVisionAI/
├── dataset/
├── notebooks/
│   └── 01_dataset_exploration.ipynb
├── src/
│   ├── preprocessing.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── explainability.py
├── app/
│   └── app.py
├── models/
├── outputs/
├── requirements.txt
├── README.md
└── .gitignore
```

## Running the Training Pipeline

Clone the repository:

```bash
git clone https://github.com/harshiapple/MedVisionAI.git
cd MedVisionAI
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Prepare the dataset and manifest, then run:

```bash
python src/train.py
```

Note: The dataset and trained checkpoint are not included in this repository. The manifest must be generated or updated for your local dataset before training.

## Disclaimer

MedVision AI is an educational and research prototype. It is not a clinically validated diagnostic system and must not be used to make medical decisions. Model performance on a public dataset does not establish clinical safety or reliability.