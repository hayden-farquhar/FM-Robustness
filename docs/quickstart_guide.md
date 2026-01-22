# Quick Start Guide: FM Robustness Study

## 1. Dataset Access

### RSNA Pneumonia Detection Challenge
- **Source:** https://www.kaggle.com/c/rsna-pneumonia-detection-challenge/data
- **Size:** ~3GB (images) + metadata CSVs
- **Files needed:**
  - `stage_2_train_images/` (26,684 DICOM images)
  - `stage_2_train_labels.csv` (patient ID, target labels)
  - `stage_2_detailed_class_info.csv` (view position, age, sex from DICOM headers)

**Kaggle CLI download:**
```bash
# Install Kaggle CLI
pip install kaggle

# Configure API key (download from kaggle.com/account)
mkdir -p ~/.kaggle
mv kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json

# Download RSNA data
kaggle competitions download -c rsna-pneumonia-detection-challenge
unzip rsna-pneumonia-detection-challenge.zip -d ./data/rsna/
```

### NIH ChestX-ray14
- **Source:** https://nihcc.app.box.com/v/ChestXray-NIHCC
- **Size:** ~42GB (112,120 PNG images)
- **Files needed:**
  - `images/` (112,120 PNG images in 12 zip files)
  - `Data_Entry_2017.csv` (labels, view position, age, gender)

**Download via wget:**
```bash
# Download metadata first
wget https://nihcc.app.box.com/shared/static/btf4x5qkf7gm1e3m0x1xq2gzb6gy2xxk -O Data_Entry_2017.csv

# Download images (12 zip files, ~3.5GB each)
for i in $(seq -w 01 12); do
  wget "https://nihcc.app.box.com/shared/static/PLACEHOLDER_$i.zip" -O images_$i.zip
done

# Note: Replace PLACEHOLDER with actual URLs from NIH Box folder
# The URLs change periodically - get current links from the NIH website
```

---

## 2. Colab Setup

### Step 1: Upload Data to Google Drive
Due to dataset size, recommend uploading to Google Drive and mounting in Colab:

```python
from google.colab import drive
drive.mount('/content/drive')

# Your data should be at:
# /content/drive/MyDrive/CXR_Data/rsna/
# /content/drive/MyDrive/CXR_Data/nih/
```

### Step 2: GPU Runtime
1. Runtime â†’ Change runtime type â†’ T4 GPU (or better)
2. Colab Pro: A100 available (recommended for faster inference)

### Step 3: Install Dependencies
```python
!pip install -q open_clip_torch transformers torchxrayvision pydicom scikit-learn matplotlib seaborn tqdm pandas numpy ftfy regex
```

---

## 3. Extract View Position from RSNA DICOM

If view position isn't in your labels CSV, extract from DICOM headers:

```python
import pydicom
import pandas as pd
from pathlib import Path
from tqdm import tqdm

def extract_dicom_metadata(image_dir):
    """Extract view position, age, sex from DICOM headers"""
    metadata = []
    
    dcm_files = list(Path(image_dir).glob('*.dcm'))
    
    for dcm_path in tqdm(dcm_files, desc="Extracting metadata"):
        try:
            dcm = pydicom.dcmread(dcm_path, stop_before_pixels=True)
            
            patient_id = dcm_path.stem
            view_position = getattr(dcm, 'ViewPosition', 'Unknown')
            patient_age = getattr(dcm, 'PatientAge', 'Unknown')
            patient_sex = getattr(dcm, 'PatientSex', 'Unknown')
            
            # Clean age (format: '045Y' -> 45)
            if isinstance(patient_age, str) and patient_age.endswith('Y'):
                patient_age = int(patient_age[:-1])
            
            metadata.append({
                'patientId': patient_id,
                'ViewPosition': view_position,
                'PatientAge': patient_age,
                'PatientSex': patient_sex
            })
        except Exception as e:
            print(f"Error reading {dcm_path}: {e}")
    
    return pd.DataFrame(metadata)

# Usage
metadata_df = extract_dicom_metadata('/content/drive/MyDrive/CXR_Data/rsna/stage_2_train_images/')
metadata_df.to_csv('rsna_metadata.csv', index=False)
```

---

## 4. Expected Folder Structure

```
/content/drive/MyDrive/CXR_Data/
â”œâ”€â”€ rsna/
â”‚   â”œâ”€â”€ stage_2_train_images/
â”‚   â”‚   â”œâ”€â”€ 0004cfab-14fd-4e49-80ba-63a80b6bddd6.dcm
â”‚   â”‚   â”œâ”€â”€ 000924cf-0f8d-42bd-9158-1af53881a557.dcm
â”‚   â”‚   â””â”€â”€ ... (26,684 files)
â”‚   â”œâ”€â”€ stage_2_train_labels.csv
â”‚   â””â”€â”€ stage_2_detailed_class_info.csv
â”‚
â”œâ”€â”€ nih/
â”‚   â”œâ”€â”€ images/
â”‚   â”‚   â”œâ”€â”€ 00000001_000.png
â”‚   â”‚   â”œâ”€â”€ 00000001_001.png
â”‚   â”‚   â””â”€â”€ ... (112,120 files)
â”‚   â””â”€â”€ Data_Entry_2017.csv
â”‚
â””â”€â”€ results/
    â””â”€â”€ (outputs will be saved here)
```

---

## 5. Model Weights

All models auto-download from HuggingFace/Google Drive on first use:

| Model | Source | Auto-download |
|-------|--------|---------------|
| BiomedCLIP | HuggingFace (`microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`) | âœ“ |
| RAD-DINO | HuggingFace (`microsoft/rad-dino`) | âœ“ |
| CheXzero | Google Drive (linked in code) | âœ“ |
| torchxrayvision | PyPI package | âœ“ |

---

## 6. Memory Management Tips for Colab

```python
# Clear CUDA cache between models
import gc
import torch

def clear_memory():
    gc.collect()
    torch.cuda.empty_cache()
    
# Use smaller batch sizes if OOM
BATCH_SIZE = 8  # Start small, increase if stable

# Monitor GPU memory
!nvidia-smi

# Use mixed precision
from torch.cuda.amp import autocast
with autocast():
    predictions = model.predict(images)
```

---

## 7. Estimated Runtimes (Colab Pro T4)

| Task | Time |
|------|------|
| RSNA inference per model | ~20-30 min |
| NIH inference per model | ~1.5-2 hours |
| RAD-DINO linear probe training | ~10 min |
| Full analysis (4 models Ã— 2 datasets) | ~12-16 hours |

**Recommendation:** Run overnight with Colab Pro's background execution.

---

## 8. Troubleshooting

### "CUDA out of memory"
- Reduce batch size
- Clear cache: `torch.cuda.empty_cache()`
- Restart runtime

### "Module not found: open_clip"
```python
!pip install open_clip_torch
```

### "RAD-DINO import error"
```python
# Alternative loading method
from transformers import AutoModel, AutoImageProcessor
model = AutoModel.from_pretrained("microsoft/rad-dino")
```

### "DICOM read error"
```python
# Some RSNA images may be corrupted
# Skip and log errors:
try:
    dcm = pydicom.dcmread(path)
except:
    print(f"Skipping corrupt file: {path}")
    continue
```

---

## 9. Quick Validation Checklist

Before running full analysis:

- [ ] GPU available: `torch.cuda.is_available()` returns `True`
- [ ] Data mounted: `ls /content/drive/MyDrive/CXR_Data/rsna/`
- [ ] Models load: Run `test_installation()` from notebook
- [ ] Small test batch works: Test on 100 images first
- [ ] Output directory writable: `mkdir ./results && ls ./results`

---

## 10. Contact & Resources

- **Study Protocol:** `FM_ViewType_Study_Protocol.md`
- **Analysis Code:** `FM_ViewType_Analysis_Colab.py`
- **Prior Study GitHub:** https://github.com/hayden-farquhar/AI-model-fairness-study

Good luck with your research! ðŸŽ¯
