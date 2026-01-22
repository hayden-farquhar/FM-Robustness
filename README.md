# Foundation Model Robustness to Technical Acquisition Parameters in Chest X-Ray AI

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![DOI](https://img.shields.io/badge/DOI-10.xxxx%2Fxxxxxx-blue)](https://doi.org/10.xxxx/xxxxxx)

**Author:** Hayden Farquhar, MBBS MPHTM

This repository contains code and analysis pipelines for the study examining whether foundation models exhibit greater robustness to chest radiograph view type (AP vs PA) compared to traditional convolutional neural networks.

## 🔬 Key Findings

- **All foundation models exhibit significant view type performance gaps** (p<0.001 for all)
- **Domain-specific training does not generalize**: CheXzero showed best performance on RSNA (14.3% gap) but collapsed on external validation (48.9% gap)
- **Self-supervised learning provides most generalizable robustness**: RAD-DINO showed consistent gaps across datasets (25.2% → 22.3%)
- **View type explains 61-100% of performance variance**, far exceeding demographic factors (<4% for sex)
- **31% of PA pneumonia cases missed by ALL models** on external validation, indicating a fundamental blind spot

## 📊 Study Overview

### Datasets
| Dataset | N | Purpose |
|---------|---|---------|
| RSNA Pneumonia Detection Challenge | 26,684 | Primary analysis |
| NIH ChestX-ray14 | 112,120 | External validation |

### Models Evaluated
| Model | Type | Training Data |
|-------|------|---------------|
| DenseNet-121 | Supervised CNN | Multi-dataset |
| BiomedCLIP | Vision-Language | PMC-15M (15M biomedical pairs) |
| RAD-DINO | Self-Supervised | 5M+ radiographs |
| CheXzero | Vision-Language | MIMIC-CXR (377K chest X-rays) |

### Main Results

| Model | RSNA Gap (95% CI) | NIH Gap (95% CI) | Change |
|-------|-------------------|------------------|--------|
| RAD-DINO | 25.2% [22.6-27.9] | **22.3%** [21.0-23.6] | -2.9% ✓ |
| DenseNet-121 | 35.7% [32.9-38.7] | 38.9% [37.7-40.2] | +3.2% |
| CheXzero | **14.3%** [11.2-17.5] | 48.9% [47.7-50.1] | +34.6% ✗ |
| BiomedCLIP | 36.1% [33.5-39.0] | 49.5% [48.3-50.7] | +13.4% |

## 📁 Repository Structure

```
├── README.md                 # This file
├── LICENSE                   # MIT License
├── requirements.txt          # Python dependencies
├── CITATION.cff             # Citation information
├── .gitignore               # Git ignore rules
│
├── code/                    # Python scripts
│   ├── fm_viewtype_analysis.py    # Core analysis functions
│   └── chexzero_evaluation.py     # CheXzero-specific evaluation
│
├── notebooks/               # Jupyter notebooks (Colab-compatible)
│   ├── 01_RSNA_analysis.ipynb          # Main RSNA analysis
│   ├── 02_supplementary_analysis.ipynb # Supplementary analyses
│   └── 03_NIH_validation.ipynb         # NIH external validation
│
├── docs/                    # Documentation
│   ├── study_protocol.md    # Full study protocol
│   ├── quickstart_guide.md  # Quick start guide
│   └── results_summary.md   # Summary of findings
│
├── results/                 # Output directory (not tracked)
│   └── .gitkeep
│
└── figures/                 # Generated figures (not tracked)
    └── .gitkeep
```

## 🚀 Quick Start

### Prerequisites
- Google Colab Pro (recommended) or local GPU environment
- Python 3.8+
- ~16GB GPU memory (T4 or better)

### Installation

```bash
# Clone the repository
git clone https://github.com/[username]/fm-robustness-cxr.git
cd fm-robustness-cxr

# Install dependencies
pip install -r requirements.txt
```

### Running the Analysis

**Option 1: Google Colab (Recommended)**
1. Upload notebooks to Google Colab
2. Enable GPU runtime (Runtime → Change runtime type → T4 GPU)
3. Run notebooks in order (01, 02, 03)

**Option 2: Local Environment**
```bash
# Install dependencies
pip install -r requirements.txt

# Run analysis scripts
python code/fm_viewtype_analysis.py
```

### Data Access

| Dataset | Source | Size |
|---------|--------|------|
| RSNA Pneumonia | [Kaggle](https://www.kaggle.com/c/rsna-pneumonia-detection-challenge) | ~3GB |
| NIH ChestX-ray14 | [NIH Box](https://nihcc.app.box.com/v/ChestXray-NIHCC) | ~42GB |

See `docs/quickstart_guide.md` for detailed data download instructions.

## 📈 Reproducing Results

### 1. RSNA Analysis (Primary)
```python
# In notebook 01_RSNA_analysis.ipynb
# Evaluates all 4 models on RSNA dataset
# Outputs: predictions, metrics, confidence intervals
```

### 2. Supplementary Analyses
```python
# In notebook 02_supplementary_analysis.ipynb
# - Calibration analysis
# - Variance decomposition
# - Prompt engineering sensitivity
# - Model agreement analysis
```

### 3. NIH External Validation
```python
# In notebook 03_NIH_validation.ipynb
# - Cross-dataset validation
# - Alternative label definitions
# - Generalizability assessment
```

## 📋 Model Weights

All models auto-download on first use:

| Model | Source | Auto-download |
|-------|--------|---------------|
| BiomedCLIP | HuggingFace | ✓ |
| RAD-DINO | HuggingFace | ✓ |
| CheXzero | Google Drive | ✓ |
| DenseNet-121 | torchxrayvision | ✓ |

## 📊 Key Metrics

- **Primary Outcome**: Sensitivity gap (AP - PA)
- **Secondary Outcomes**: AUC, calibration (ECE, Brier), variance decomposition
- **Statistical Methods**: Bootstrap CI (n=2,000), permutation testing (n=10,000)

## 📝 Citation

If you use this code or findings in your research, please cite:

```bibtex
@article{farquhar2026foundation,
  title={Foundation Model Robustness to Technical Acquisition Parameters in Chest X-Ray AI: A Multi-Architecture Comparative Study},
  author={Farquhar, Hayden},
  journal={[Journal]},
  year={2026},
  doi={10.xxxx/xxxxxx}
}
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📧 Contact

For questions about this research, please contact [email address].

## 🙏 Acknowledgments

- Computational resources provided by Google Colab Pro
- RSNA Pneumonia Detection Challenge organizers
- NIH Clinical Center for ChestX-ray14 dataset
- Model developers: Microsoft (BiomedCLIP, RAD-DINO), Stanford (CheXzero), torchxrayvision team

---

**Note**: This repository accompanies the manuscript "Foundation Model Robustness to Technical Acquisition Parameters in Chest X-Ray AI" submitted to [Journal Name]. Raw prediction files and large datasets are not included due to size constraints but can be generated using the provided code.
