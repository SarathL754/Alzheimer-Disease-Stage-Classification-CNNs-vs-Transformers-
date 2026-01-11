# 🧠 Alzheimer’s Disease Stage Classification — CNNs vs Vision Transformers

This repository contains an experimental Jupyter Notebook (Alzheimer_Classification.ipynb) that investigates and compares Convolutional Neural Networks (CNNs) and Vision Transformer (ViT)-based models for classifying Alzheimer’s disease stages using brain MRI images. The goal is to evaluate model performance, analyze error modes, and study interpretability for medical imaging.

---

## Project Overview

- Objective
  - Classify brain MRI images into four Alzheimer’s stages: Mild Demented, Moderate Demented, Non Demented, Very Mild Demented.
  - Compare CNN and Transformer-based vision models on MRI data.
  - Perform error analysis and study model interpretability.

- Notebook
  - `Alzheimer_Classification.ipynb` — main notebook that contains data loading, preprocessing, model training, evaluation, comparisons, and analysis.

---

## Dataset

- Source: Roboflow — "Alzheimer Computer Vision Model"
- Size: ~6,400 MRI images
- Classes (4):
  - Mild Demented
  - Moderate Demented
  - Non Demented
  - Very Mild Demented
- Data split: Predefined train / valid / test sets (provided in the dataset)
- Notes:
  - Images are grayscale MRI scans with high structural information and relatively low texture variation — this influences which architectures work best.

---

## Models Implemented

### CNN-based
- ResNet18
  - Strong inductive bias for local spatial patterns
  - Fast convergence; good baseline performance
- EfficientNet-B0
  - Compound scaling of depth/width/resolution
  - Best overall accuracy and F1 in experiments; efficient and stable on medical images

### Transformer-based
- Vision Transformer (ViT)
  - Global attention over image patches
  - Generally requires more data to generalize; underperformed on this dataset
- Swin Transformer
  - Hierarchical transformer with local-window attention
  - Better than ViT on this dataset, but still inferior to CNNs and more computationally expensive

---

## Preprocessing & Augmentation

- Resize images to 224 × 224
- Convert images to tensors and normalize (use dataset-specific or ImageNet mean/std as applicable)
- Conservative augmentation only (to preserve anatomical validity):
  - No aggressive rotations
  - No color jitter
  - No strong geometric distortions
- Rationale: MRI anatomy must be preserved — heavy augmentations risk altering medically-relevant features.

---

## Evaluation Metrics

- Accuracy
- Macro F1-score
- Weighted F1-score
- Confusion Matrix (raw and normalized)
- Per-class precision and recall
- Error-pair analysis (identify the most confused class pairs)

---

## Results — Model Performance

| Model               | Accuracy | Macro F1 | Weighted F1 |
|---------------------|--------:|---------:|------------:|
| EfficientNet-B0     | 0.9684  | 0.9708   | 0.9682      |
| ResNet18            | 0.9562  | 0.9592   | 0.9556      |
| Swin Transformer    | 0.8567  | 0.8663   | 0.8547      |
| ViT                 | 0.8477  | 0.8606   | 0.8485      |

---

## Key Insights & Findings

1. CNNs outperform Vision Transformers on MRI data
   - CNNs leverage local texture and edge patterns that are abundant in MRI scans.
   - Transformers, which benefit from high semantic diversity and scale, do not generalize as well here.

2. EfficientNet-B0 is the top-performing model
   - Best accuracy and F1 scores.
   - Fewer misclassifications among dementia stages; good generalization with modest parameter count.

3. Transformers struggle with fine-grained stage distinctions
   - Frequent confusions such as:
     - Very Mild Demented ↔ Non Demented
     - Mild Demented ↔ Very Mild Demented
   - These confusions reflect subtle anatomical differences that are hard for global-attention models without large training sets.

4. Swin > ViT, but still inferior to CNNs
   - Hierarchical local attention helps Swin, but it remains data-hungry and computationally heavier than CNN baselines.

---

## Common Error Patterns

- Most confused class pairs across models:
  - Very Mild Demented → Non Demented
  - Non Demented → Very Mild Demented

These reflect clinically-realistic ambiguity: early-stage Alzheimer’s changes are subtle even for expert human raters.

---

## Project Structure

- Alzheimer_Classification.ipynb   — Main notebook (data preprocessing, training, evaluation, comparisons)
- README.md                        — This file
- train/                           — Training images (organized per the dataset)
- valid/                           — Validation images
- test/                            — Test images

(If your dataset or artifacts are stored elsewhere, adjust the paths in the notebook accordingly.)

---

## How to run (recommended)

1. Clone the repository
   - git clone https://github.com/SarathL754/Alzheimer-Disease-Stage-Classification-CNNs-vs-Transformers-.git

2. Create and activate environment (example)
   - conda create -n ad-classify python=3.9 -y
   - conda activate ad-classify
   - pip install -r requirements.txt
   - Or install packages manually: torch, torchvision, timm, transformers, numpy, pandas, scikit-learn, matplotlib, seaborn, pillow, tqdm, nibabel (if using NIfTI)

3. Place the dataset into the expected folders or update the notebook paths:
   - train/, valid/, test/ directories or follow the notebook's data-loading cell.

4. Open and run the notebook
   - jupyter lab
   - Open `Alzheimer_Classification.ipynb` and run cells sequentially. Long training cells can be run on GPU (recommended).

---

## Future Work

- Cross-dataset generalization (validate on other public AD datasets)
- Attention/activation visualization:
  - Grad-CAM for CNNs
  - Attention map visualizations for ViT/Swin
- Domain adaptation techniques for robust medical imaging models
- Build a reusable training pipeline and CLI/scripting interface
- Optimize or distill a lightweight, deployment-ready model

---

## Conclusion

Model choice should be driven by data characteristics. For structured, low-texture medical imaging such as MRI scans, CNNs remain strong baselines and outperformed Vision Transformers in this project. EfficientNet-B0 showed the best trade-off between performance and efficiency. Transformers may improve with larger, more diverse medical image datasets or additional domain-specific pretraining.

---

## Contact & License

- Author: SarathL754
- GitHub: https://github.com/SarathL754
- License: Add a LICENSE file to the repository (e.g., MIT or Apache-2.0) if you want to share the code publicly.

If you’d like, I can:
- Convert this README into a polished GitHub `README.md` with badges and a short demo GIF.
- Generate a `requirements.txt` by extracting the notebook imports if you paste the import cells from the notebook.
- Add runnable scripts (train/eval) extracted and refactored from the notebook.
