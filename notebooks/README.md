# Analysis Notebooks

These Jupyter notebooks implement the complete analysis pipeline for the foundation model robustness study. They are designed to run in Google Colab Pro with GPU acceleration.

## Notebook Order

Run the notebooks in numerical order:

### 1. `01_RSNA_analysis.ipynb` - Primary Analysis
**Runtime:** ~2-3 hours on T4 GPU

This notebook performs the main analysis on the RSNA Pneumonia Detection Challenge dataset:
- Environment setup and dependency installation
- Data loading and preprocessing
- Model inference for all 4 architectures (DenseNet-121, BiomedCLIP, RAD-DINO, CheXzero)
- View-stratified performance metrics
- Bootstrap confidence intervals
- Initial results and figures

### 2. `02_supplementary_analysis.ipynb` - Supplementary Analyses
**Runtime:** ~30-60 minutes

This notebook performs additional analyses:
- Calibration analysis (ECE, Brier scores)
- Variance decomposition
- Prompt engineering sensitivity analysis (BiomedCLIP)
- k-NN vs linear probe comparison (RAD-DINO)
- Model agreement analysis
- Additional visualizations

### 3. `03_NIH_validation.ipynb` - External Validation
**Runtime:** ~8-12 hours on T4 GPU (large dataset)

This notebook performs external validation on NIH ChestX-ray14:
- NIH data loading and preprocessing
- Checkpoint/resume functionality for long runs
- Model inference across 112,120 images
- Cross-dataset comparison
- Alternative label definitions
- Generalizability assessment

## Setup Instructions

### Google Colab (Recommended)

1. Upload notebook to Google Colab
2. Go to Runtime → Change runtime type → Select "T4 GPU"
3. Mount Google Drive when prompted
4. Update data paths in the notebook to your Google Drive location
5. Run cells sequentially

### Local Environment

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r ../requirements.txt

# Launch Jupyter
jupyter notebook
```

## Data Requirements

Before running, ensure you have:

1. **RSNA Dataset** (~3GB)
   - Download from [Kaggle](https://www.kaggle.com/c/rsna-pneumonia-detection-challenge)
   - Extract to your data directory

2. **NIH ChestX-ray14** (~42GB) - for notebook 03 only
   - Download from [NIH Box](https://nihcc.app.box.com/v/ChestXray-NIHCC)
   - Extract all image archives

## Output Files

Each notebook generates:
- Prediction CSV files (`*_predictions.csv`)
- Summary statistics (`*_summary.csv`)
- Figures (PNG/PDF)

All outputs are saved to the `results/` and `figures/` directories.

## Memory Management

For T4 GPU (16GB VRAM):
- Batch size of 32 works for most models
- If OOM errors occur, reduce batch size to 16 or 8
- Clear GPU memory between models: `torch.cuda.empty_cache()`

## Troubleshooting

**"CUDA out of memory"**
- Reduce batch size
- Add `torch.cuda.empty_cache()` between model runs
- Restart runtime and re-run

**"Module not found"**
- Re-run the installation cell
- Check that you're using a GPU runtime

**"File not found"**
- Verify your data paths match your Google Drive structure
- Ensure dataset is fully extracted
