# =============================================================================
# CheXzero Full Dataset Evaluation - Google Colab Cells
# Run CheXzero on the complete RSNA dataset (n=26,684)
# 
# This replaces the stratified n=4,000 sample with full dataset evaluation
# to ensure consistent sample sizes across all models
#
# Prerequisites: 
# - Google Colab Pro (for extended runtime)
# - T4 GPU or better
# - RSNA dataset in Google Drive (already extracted)
# =============================================================================

# =============================================================================
# CELL 1: Environment Setup
# =============================================================================
# Run this cell first - installs all dependencies

# Install core dependencies
!pip install -q torch torchvision
!pip install -q ftfy regex tqdm pandas numpy scikit-learn matplotlib seaborn
!pip install -q pydicom

# Install CLIP
!pip install -q git+https://github.com/openai/CLIP.git

# Install gdown for downloading CheXzero weights
!pip install -q gdown

# Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

# Check GPU
import torch
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# =============================================================================
# CELL 2: Import Libraries
# =============================================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from tqdm.auto import tqdm
import warnings
import gc
warnings.filterwarnings('ignore')

# PyTorch
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# CLIP
import clip

# Metrics
from sklearn.metrics import (
    roc_auc_score, confusion_matrix, roc_curve, brier_score_loss
)
from sklearn.calibration import calibration_curve

# Set random seeds
np.random.seed(42)
torch.manual_seed(42)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

# =============================================================================
# CELL 3: Download CheXzero Weights
# =============================================================================
# CheXzero uses a fine-tuned CLIP model
# Weights available from the original paper's release

import gdown

# CheXzero model weights (from the original release)
# Primary link - Google Drive
CHEXZERO_WEIGHTS_URL = "https://drive.google.com/uc?id=1bTQNckG0LY8nnPdLZrXLTDsj6O0gW_WN"

# Create weights directory
WEIGHTS_DIR = "/content/chexzero_weights"
WEIGHTS_PATH = os.path.join(WEIGHTS_DIR, "best_64_5e-05_original_22000_0.864.pt")

os.makedirs(WEIGHTS_DIR, exist_ok=True)

if not os.path.exists(WEIGHTS_PATH):
    print("Downloading CheXzero weights...")
    print("This may take a few minutes (~400MB)")
    try:
        gdown.download(CHEXZERO_WEIGHTS_URL, WEIGHTS_PATH, quiet=False)
        print(f"âœ“ Weights downloaded to {WEIGHTS_PATH}")
    except Exception as e:
        print(f"Error downloading: {e}")
        print("\nAlternative: Download manually from:")
        print("https://drive.google.com/file/d/1bTQNckG0LY8nnPdLZrXLTDsj6O0gW_WN")
        print(f"Then upload to: {WEIGHTS_PATH}")
else:
    print(f"âœ“ Weights already exist at {WEIGHTS_PATH}")

# Verify file size (should be ~400MB)
if os.path.exists(WEIGHTS_PATH):
    size_mb = os.path.getsize(WEIGHTS_PATH) / (1024 * 1024)
    print(f"  File size: {size_mb:.1f} MB")

# =============================================================================
# CELL 4: CheXzero Model Class
# =============================================================================

class CheXzeroModel:
    """
    CheXzero model wrapper for zero-shot pneumonia classification
    
    CheXzero is a CLIP-based model fine-tuned on MIMIC-CXR chest X-rays
    with paired radiology reports.
    
    Reference: Tiu et al., Nature Biomedical Engineering 2022
    """
    
    def __init__(self, weights_path=None, device='cuda'):
        print("Loading CheXzero model...")
        
        # Load base CLIP model (ViT-B/32 architecture)
        self.model, self.preprocess = clip.load("ViT-B/32", device=device, jit=False)
        
        # Load CheXzero fine-tuned weights if provided
        if weights_path and os.path.exists(weights_path):
            print(f"  Loading fine-tuned weights from {weights_path}")
            checkpoint = torch.load(weights_path, map_location=device)
            
            # Handle different checkpoint formats
            if isinstance(checkpoint, dict):
                if 'model_state_dict' in checkpoint:
                    state_dict = checkpoint['model_state_dict']
                elif 'state_dict' in checkpoint:
                    state_dict = checkpoint['state_dict']
                else:
                    state_dict = checkpoint
            else:
                state_dict = checkpoint
            
            # Load weights (allow partial loading)
            try:
                self.model.load_state_dict(state_dict, strict=True)
                print("  âœ“ Loaded with strict=True")
            except:
                self.model.load_state_dict(state_dict, strict=False)
                print("  âœ“ Loaded with strict=False (some weights may be missing)")
        else:
            print("  Using base CLIP weights (no CheXzero fine-tuning)")
        
        self.model = self.model.to(device)
        self.model.eval()
        self.device = device
        
        # Define prompts following CheXzero paper methodology
        # These are simpler, clinically-relevant prompts
        self.positive_prompts = [
            "findings consistent with pneumonia",
            "pneumonia",
            "there is pneumonia",
        ]
        self.negative_prompts = [
            "no pneumonia",
            "no evidence of pneumonia",
            "normal",
        ]
        
        # Pre-encode text prompts for efficiency
        self._encode_prompts()
        
        print("âœ“ CheXzero model loaded successfully!")
        
    def _encode_prompts(self):
        """Pre-encode and cache text embeddings"""
        with torch.no_grad():
            # Tokenize positive prompts
            pos_tokens = clip.tokenize(self.positive_prompts).to(self.device)
            pos_features = self.model.encode_text(pos_tokens)
            pos_features = pos_features / pos_features.norm(dim=-1, keepdim=True)
            self.pos_features = pos_features.mean(dim=0, keepdim=True)
            
            # Tokenize negative prompts
            neg_tokens = clip.tokenize(self.negative_prompts).to(self.device)
            neg_features = self.model.encode_text(neg_tokens)
            neg_features = neg_features / neg_features.norm(dim=-1, keepdim=True)
            self.neg_features = neg_features.mean(dim=0, keepdim=True)
    
    def get_transform(self):
        """Get CLIP image preprocessing transform"""
        return self.preprocess
    
    @torch.no_grad()
    def predict(self, images):
        """
        Zero-shot pneumonia classification
        
        Args:
            images: Batch of preprocessed images [B, C, H, W]
            
        Returns:
            Pneumonia probability scores [B] (numpy array)
        """
        images = images.to(self.device)
        
        # Encode images
        image_features = self.model.encode_image(images)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        
        # Convert to float32 for computation (CLIP may use fp16)
        image_features = image_features.float()
        pos_features = self.pos_features.float()
        neg_features = self.neg_features.float()
        
        # Compute cosine similarities
        pos_sim = (image_features @ pos_features.T).squeeze(-1)
        neg_sim = (image_features @ neg_features.T).squeeze(-1)
        
        # Convert to probabilities using softmax with temperature scaling
        logits = torch.stack([neg_sim, pos_sim], dim=-1) * 100  # Temperature = 100
        probs = F.softmax(logits, dim=-1)[:, 1]  # Get pneumonia probability
        
        return probs.cpu().numpy()

# =============================================================================
# CELL 5: Dataset Class
# =============================================================================

class RSNADataset(Dataset):
    """RSNA Pneumonia Detection Challenge dataset for CheXzero evaluation"""
    
    def __init__(self, image_dir, labels_df, transform=None):
        """
        Args:
            image_dir: Path to DICOM images
            labels_df: DataFrame with patientId, Target, ViewPosition, etc.
            transform: CLIP preprocessing transform
        """
        self.image_dir = image_dir
        self.labels_df = labels_df.reset_index(drop=True)
        self.transform = transform
        
    def __len__(self):
        return len(self.labels_df)
    
    def __getitem__(self, idx):
        row = self.labels_df.iloc[idx]
        patient_id = row['patientId']
        
        # Load DICOM image
        dcm_path = os.path.join(self.image_dir, f"{patient_id}.dcm")
        
        try:
            import pydicom
            dcm = pydicom.dcmread(dcm_path)
            pixel_array = dcm.pixel_array.astype(np.float32)
            
            # Normalize to 0-255
            pixel_array = ((pixel_array - pixel_array.min()) / 
                          (pixel_array.max() - pixel_array.min() + 1e-8) * 255)
            pixel_array = pixel_array.astype(np.uint8)
            
            # Convert to RGB PIL Image
            image = Image.fromarray(pixel_array).convert('RGB')
            
        except Exception as e:
            print(f"Error loading {patient_id}: {e}")
            # Return black image as fallback
            image = Image.new('RGB', (224, 224), (0, 0, 0))
        
        # Apply CLIP preprocessing
        if self.transform:
            image = self.transform(image)
        
        return {
            'image': image,
            'label': torch.tensor(row['Target'], dtype=torch.float32),
            'view': row['ViewPosition'],
            'age': row.get('PatientAge', -1),
            'sex': row.get('PatientSex', 'U'),
            'patient_id': patient_id
        }

# =============================================================================
# CELL 6: Load Dataset
# =============================================================================

# ============ UPDATE THIS PATH ============
DATA_DIR = '/content/drive/MyDrive/Research Data/rsna'  # Your RSNA data path
# ==========================================

# Check if data exists
if not os.path.exists(DATA_DIR):
    print(f"ERROR: Data directory not found: {DATA_DIR}")
    print("Please update DATA_DIR to point to your RSNA data")
else:
    print(f"âœ“ Found data directory: {DATA_DIR}")

# Load the merged dataset (with view position from previous analysis)
DATASET_CSV = os.path.join(DATA_DIR, 'rsna_full_dataset.csv')

if os.path.exists(DATASET_CSV):
    rsna_df = pd.read_csv(DATASET_CSV)
    print(f"âœ“ Loaded dataset: {len(rsna_df)} images")
else:
    # Alternative: Load from separate files
    print("rsna_full_dataset.csv not found, attempting to create...")
    labels_df = pd.read_csv(os.path.join(DATA_DIR, 'stage_2_train_labels.csv'))
    metadata_df = pd.read_csv(os.path.join(DATA_DIR, 'rsna_dicom_metadata.csv'))
    
    # Get unique patients (one row per patient)
    labels_unique = labels_df.groupby('patientId')['Target'].max().reset_index()
    rsna_df = labels_unique.merge(metadata_df, on='patientId', how='inner')
    print(f"âœ“ Created dataset: {len(rsna_df)} images")

# Filter to AP and PA views only
rsna_df = rsna_df[rsna_df['ViewPosition'].isin(['AP', 'PA'])].copy()

# Print dataset summary
print(f"\n=== DATASET SUMMARY ===")
print(f"Total images: {len(rsna_df)}")
print(f"\nView distribution:")
print(rsna_df['ViewPosition'].value_counts())
print(f"\nPneumonia prevalence by view:")
print(rsna_df.groupby('ViewPosition')['Target'].agg(['count', 'sum', 'mean']))

# Set image directory
IMAGE_DIR = os.path.join(DATA_DIR, 'stage_2_train_images')
LOCAL_IMAGE_DIR = '/content/rsna_images'  # Local copy if available

# Use local copy if available (faster I/O)
if os.path.exists(LOCAL_IMAGE_DIR):
    IMAGE_DIR = LOCAL_IMAGE_DIR
    print(f"\nâœ“ Using local image cache: {IMAGE_DIR}")
else:
    print(f"\nâš  Using Drive images (slower): {IMAGE_DIR}")
    print("  Consider copying to /content/rsna_images for faster processing")

# =============================================================================
# CELL 7: Initialize Model and Run Inference
# =============================================================================

# Clear GPU memory
gc.collect()
torch.cuda.empty_cache()

# Initialize CheXzero model
chexzero_model = CheXzeroModel(weights_path=WEIGHTS_PATH, device=DEVICE)

# Create dataset and dataloader
transform = chexzero_model.get_transform()
dataset = RSNADataset(IMAGE_DIR, rsna_df, transform=transform)

# Batch size - adjust based on GPU memory
# T4 (16GB): 32-64 should work
# If OOM, reduce to 16 or 8
BATCH_SIZE = 32

dataloader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2,
    pin_memory=True,
    prefetch_factor=2
)

print(f"\n=== RUNNING CHEXZERO INFERENCE ===")
print(f"Dataset size: {len(dataset)} images")
print(f"Batch size: {BATCH_SIZE}")
print(f"Total batches: {len(dataloader)}")
print(f"Estimated time: ~20-30 minutes on T4 GPU")
print()

# Run inference
all_results = []

for batch in tqdm(dataloader, desc="CheXzero Inference"):
    images = batch['image']
    
    # Get predictions
    probs = chexzero_model.predict(images)
    
    # Store results
    for i in range(len(probs)):
        all_results.append({
            'patientId': batch['patient_id'][i],
            'label': batch['label'][i].item(),
            'pred_prob': probs[i],
            'view': batch['view'][i],
            'age': batch['age'][i].item() if torch.is_tensor(batch['age'][i]) else batch['age'][i],
            'sex': batch['sex'][i]
        })

# Convert to DataFrame
results_df = pd.DataFrame(all_results)

print(f"\nâœ“ Inference complete!")
print(f"  Predictions: {len(results_df)}")

# =============================================================================
# CELL 8: Compute View-Stratified Metrics
# =============================================================================

def compute_view_metrics(df, global_threshold=None):
    """Compute comprehensive metrics stratified by view type"""
    
    # Find optimal threshold using Youden's J
    if global_threshold is None:
        fpr, tpr, thresholds = roc_curve(df['label'], df['pred_prob'])
        j_scores = tpr - fpr
        global_threshold = thresholds[np.argmax(j_scores)]
    
    df = df.copy()
    df['pred'] = (df['pred_prob'] >= global_threshold).astype(int)
    
    results = {'threshold': global_threshold}
    
    # Overall AUC
    results['overall_auc'] = roc_auc_score(df['label'], df['pred_prob'])
    
    # Metrics by view
    for view in ['AP', 'PA']:
        view_df = df[df['view'] == view]
        pos_df = view_df[view_df['label'] == 1]
        neg_df = view_df[view_df['label'] == 0]
        
        tp = (pos_df['pred'] == 1).sum()
        fn = (pos_df['pred'] == 0).sum()
        tn = (neg_df['pred'] == 0).sum()
        fp = (neg_df['pred'] == 1).sum()
        
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        auc = roc_auc_score(view_df['label'], view_df['pred_prob'])
        
        results[view] = {
            'n': len(view_df),
            'n_positive': int(tp + fn),
            'sensitivity': sensitivity,
            'specificity': specificity,
            'auc': auc,
            'tp': int(tp), 'fn': int(fn), 'tn': int(tn), 'fp': int(fp)
        }
    
    # View gap
    results['sensitivity_gap'] = results['AP']['sensitivity'] - results['PA']['sensitivity']
    results['auc_gap'] = results['AP']['auc'] - results['PA']['auc']
    
    # Odds ratio for missed diagnosis
    pa_miss = results['PA']['fn']
    pa_detect = results['PA']['tp']
    ap_miss = results['AP']['fn']
    ap_detect = results['AP']['tp']
    
    if ap_miss > 0 and pa_detect > 0 and ap_detect > 0:
        results['or_miss'] = (pa_miss / pa_detect) / (ap_miss / ap_detect)
    else:
        results['or_miss'] = np.nan
    
    return results

# Compute metrics
metrics = compute_view_metrics(results_df)

print("\n" + "=" * 70)
print("CHEXZERO RESULTS - FULL DATASET (n=26,684)")
print("=" * 70)
print(f"\nOverall AUC: {metrics['overall_auc']:.3f}")
print(f"Optimal threshold: {metrics['threshold']:.4f}")

print(f"\n--- AP View (n={metrics['AP']['n']}, {metrics['AP']['n_positive']} pneumonia) ---")
print(f"  Sensitivity: {metrics['AP']['sensitivity']*100:.1f}%")
print(f"  Specificity: {metrics['AP']['specificity']*100:.1f}%")
print(f"  AUC: {metrics['AP']['auc']:.3f}")

print(f"\n--- PA View (n={metrics['PA']['n']}, {metrics['PA']['n_positive']} pneumonia) ---")
print(f"  Sensitivity: {metrics['PA']['sensitivity']*100:.1f}%")
print(f"  Specificity: {metrics['PA']['specificity']*100:.1f}%")
print(f"  AUC: {metrics['PA']['auc']:.3f}")

print(f"\n*** VIEW TYPE GAP ***")
print(f"  Sensitivity Gap: {metrics['sensitivity_gap']*100:.1f}%")
print(f"  AUC Gap: {metrics['auc_gap']:.3f}")
print(f"  OR for Missed Diagnosis (PA vs AP): {metrics['or_miss']:.2f}")

# =============================================================================
# CELL 9: Bootstrap Confidence Intervals
# =============================================================================

def bootstrap_analysis(df, n_bootstrap=2000, confidence=0.95):
    """Compute bootstrap confidence intervals for all metrics"""
    
    # Get global threshold
    fpr, tpr, thresholds = roc_curve(df['label'], df['pred_prob'])
    j_scores = tpr - fpr
    global_threshold = thresholds[np.argmax(j_scores)]
    
    # Storage
    gaps = []
    ap_sens = []
    pa_sens = []
    aucs = []
    or_misses = []
    
    print(f"\nComputing {n_bootstrap} bootstrap samples...")
    
    for _ in tqdm(range(n_bootstrap), desc="Bootstrap"):
        # Stratified bootstrap (preserve view/disease distribution)
        sample = df.groupby(['view', 'label']).apply(
            lambda x: x.sample(n=len(x), replace=True)
        ).reset_index(drop=True)
        
        sample['pred'] = (sample['pred_prob'] >= global_threshold).astype(int)
        
        # AP metrics
        ap_pos = sample[(sample['view'] == 'AP') & (sample['label'] == 1)]
        ap_s = ap_pos['pred'].mean() if len(ap_pos) > 0 else 0
        
        # PA metrics
        pa_pos = sample[(sample['view'] == 'PA') & (sample['label'] == 1)]
        pa_s = pa_pos['pred'].mean() if len(pa_pos) > 0 else 0
        
        gaps.append(ap_s - pa_s)
        ap_sens.append(ap_s)
        pa_sens.append(pa_s)
        
        # AUC
        try:
            aucs.append(roc_auc_score(sample['label'], sample['pred_prob']))
        except:
            pass
        
        # Odds ratio
        ap_tp = ((sample['view'] == 'AP') & (sample['label'] == 1) & (sample['pred'] == 1)).sum()
        ap_fn = ((sample['view'] == 'AP') & (sample['label'] == 1) & (sample['pred'] == 0)).sum()
        pa_tp = ((sample['view'] == 'PA') & (sample['label'] == 1) & (sample['pred'] == 1)).sum()
        pa_fn = ((sample['view'] == 'PA') & (sample['label'] == 1) & (sample['pred'] == 0)).sum()
        
        if ap_fn > 0 and pa_tp > 0 and ap_tp > 0:
            or_miss = (pa_fn / pa_tp) / (ap_fn / ap_tp)
            or_misses.append(or_miss)
    
    alpha = (1 - confidence) / 2
    
    return {
        'gap': {
            'mean': np.mean(gaps),
            'ci_low': np.percentile(gaps, alpha * 100),
            'ci_high': np.percentile(gaps, (1 - alpha) * 100)
        },
        'ap_sens': {
            'mean': np.mean(ap_sens),
            'ci_low': np.percentile(ap_sens, alpha * 100),
            'ci_high': np.percentile(ap_sens, (1 - alpha) * 100)
        },
        'pa_sens': {
            'mean': np.mean(pa_sens),
            'ci_low': np.percentile(pa_sens, alpha * 100),
            'ci_high': np.percentile(pa_sens, (1 - alpha) * 100)
        },
        'auc': {
            'mean': np.mean(aucs),
            'ci_low': np.percentile(aucs, alpha * 100),
            'ci_high': np.percentile(aucs, (1 - alpha) * 100)
        },
        'or_miss': {
            'mean': np.mean(or_misses),
            'ci_low': np.percentile(or_misses, alpha * 100),
            'ci_high': np.percentile(or_misses, (1 - alpha) * 100)
        } if or_misses else None
    }

# Run bootstrap
bootstrap = bootstrap_analysis(results_df, n_bootstrap=2000)

print("\n" + "=" * 70)
print("CHEXZERO RESULTS WITH 95% CONFIDENCE INTERVALS")
print("=" * 70)
print(f"\nAUC: {bootstrap['auc']['mean']:.3f} [{bootstrap['auc']['ci_low']:.3f}-{bootstrap['auc']['ci_high']:.3f}]")
print(f"AP Sensitivity: {bootstrap['ap_sens']['mean']*100:.1f}% [{bootstrap['ap_sens']['ci_low']*100:.1f}-{bootstrap['ap_sens']['ci_high']*100:.1f}%]")
print(f"PA Sensitivity: {bootstrap['pa_sens']['mean']*100:.1f}% [{bootstrap['pa_sens']['ci_low']*100:.1f}-{bootstrap['pa_sens']['ci_high']*100:.1f}%]")
print(f"\n*** Sensitivity Gap: {bootstrap['gap']['mean']*100:.1f}% [{bootstrap['gap']['ci_low']*100:.1f}-{bootstrap['gap']['ci_high']*100:.1f}%] ***")
if bootstrap['or_miss']:
    print(f"OR for Missed Diagnosis: {bootstrap['or_miss']['mean']:.2f} [{bootstrap['or_miss']['ci_low']:.2f}-{bootstrap['or_miss']['ci_high']:.2f}]")

# =============================================================================
# CELL 10: Calibration Analysis
# =============================================================================

def compute_calibration(df, n_bins=10):
    """Compute calibration metrics by view type"""
    
    results = {}
    
    for view in ['AP', 'PA', 'Overall']:
        if view == 'Overall':
            view_df = df
        else:
            view_df = df[df['view'] == view]
        
        y_true = view_df['label'].values
        y_prob = view_df['pred_prob'].values
        
        # Brier score
        brier = brier_score_loss(y_true, y_prob)
        
        # Calibration curve
        try:
            prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy='uniform')
            
            # ECE calculation
            bin_counts = np.histogram(y_prob, bins=n_bins, range=(0, 1))[0]
            bin_counts_nonzero = bin_counts[bin_counts > 0]
            
            if len(prob_true) > 0 and len(bin_counts_nonzero) > 0:
                min_len = min(len(prob_true), len(bin_counts_nonzero))
                ece = np.sum(np.abs(prob_true[:min_len] - prob_pred[:min_len]) * 
                            (bin_counts_nonzero[:min_len] / len(y_prob)))
            else:
                ece = np.nan
        except:
            ece = np.nan
            prob_true, prob_pred = [], []
        
        results[view] = {
            'brier': brier,
            'ece': ece,
            'n': len(view_df),
            'prob_true': prob_true,
            'prob_pred': prob_pred
        }
    
    return results

calibration = compute_calibration(results_df)

print("\n" + "=" * 70)
print("CALIBRATION ANALYSIS")
print("=" * 70)
for view, cal in calibration.items():
    print(f"\n{view} (n={cal['n']}):")
    print(f"  ECE: {cal['ece']:.3f}")
    print(f"  Brier Score: {cal['brier']:.3f}")

# =============================================================================
# CELL 11: Variance Decomposition
# =============================================================================

def variance_decomposition(df, threshold):
    """Compute variance explained by view, age, sex"""
    
    df = df.copy()
    df['pred'] = (df['pred_prob'] >= threshold).astype(int)
    
    # Get positive cases only
    pos_df = df[df['label'] == 1].copy()
    
    decomp = {}
    
    # View contribution
    view_sens = pos_df.groupby('view')['pred'].mean()
    if len(view_sens) >= 2:
        decomp['view'] = view_sens.max() - view_sens.min()
    
    # Age contribution (bin into groups)
    pos_df['age_group'] = pd.cut(pos_df['age'], bins=[0, 40, 60, 80, 120], 
                                  labels=['<40', '40-60', '60-80', '80+'])
    age_sens = pos_df.groupby('age_group')['pred'].mean().dropna()
    if len(age_sens) >= 2:
        decomp['age'] = age_sens.max() - age_sens.min()
    
    # Sex contribution
    sex_sens = pos_df.groupby('sex')['pred'].mean()
    if len(sex_sens) >= 2:
        decomp['sex'] = sex_sens.max() - sex_sens.min()
    
    # Normalize to percentages
    total = sum(decomp.values())
    if total > 0:
        decomp_pct = {k: v/total * 100 for k, v in decomp.items()}
    else:
        decomp_pct = {k: 0 for k in decomp}
    
    return decomp, decomp_pct

_, var_decomp = variance_decomposition(results_df, metrics['threshold'])

print("\n" + "=" * 70)
print("VARIANCE DECOMPOSITION")
print("=" * 70)
print(f"View type: {var_decomp.get('view', 0):.1f}%")
print(f"Age: {var_decomp.get('age', 0):.1f}%")
print(f"Sex: {var_decomp.get('sex', 0):.1f}%")

# =============================================================================
# CELL 12: Save Results
# =============================================================================

# Create output directory
OUTPUT_DIR = os.path.join(DATA_DIR, 'chexzero_full_results')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Save raw predictions
results_df.to_csv(os.path.join(OUTPUT_DIR, 'chexzero_predictions_full.csv'), index=False)

# Save summary
summary = {
    'model': 'CheXzero',
    'dataset': 'RSNA_full',
    'n_total': len(results_df),
    'n_ap': metrics['AP']['n'],
    'n_pa': metrics['PA']['n'],
    'auc_overall': metrics['overall_auc'],
    'auc_ap': metrics['AP']['auc'],
    'auc_pa': metrics['PA']['auc'],
    'sensitivity_ap': metrics['AP']['sensitivity'],
    'sensitivity_pa': metrics['PA']['sensitivity'],
    'sensitivity_gap': metrics['sensitivity_gap'],
    'gap_ci_low': bootstrap['gap']['ci_low'],
    'gap_ci_high': bootstrap['gap']['ci_high'],
    'or_miss': metrics['or_miss'],
    'ece_ap': calibration['AP']['ece'],
    'ece_pa': calibration['PA']['ece'],
    'brier_ap': calibration['AP']['brier'],
    'brier_pa': calibration['PA']['brier'],
    'var_view': var_decomp.get('view', 0),
    'var_age': var_decomp.get('age', 0),
    'var_sex': var_decomp.get('sex', 0),
}

summary_df = pd.DataFrame([summary])
summary_df.to_csv(os.path.join(OUTPUT_DIR, 'chexzero_summary_full.csv'), index=False)

print("\n" + "=" * 70)
print("RESULTS SAVED")
print("=" * 70)
print(f"Output directory: {OUTPUT_DIR}")
print(f"Files:")
print(f"  - chexzero_predictions_full.csv ({len(results_df)} predictions)")
print(f"  - chexzero_summary_full.csv (summary statistics)")

# =============================================================================
# CELL 13: Compare with Other Models
# =============================================================================

print("\n" + "=" * 70)
print("COMPARISON WITH OTHER MODELS")
print("=" * 70)

comparison = {
    'CheXzero (Full, n=26684)': {
        'auc': metrics['overall_auc'],
        'ap_sens': metrics['AP']['sensitivity'],
        'pa_sens': metrics['PA']['sensitivity'],
        'gap': metrics['sensitivity_gap'],
        'gap_ci': f"[{bootstrap['gap']['ci_low']*100:.1f}-{bootstrap['gap']['ci_high']*100:.1f}%]"
    },
    'CheXzero (Stratified, n=4000)*': {
        'auc': 0.830,
        'ap_sens': 0.897,
        'pa_sens': 0.754,
        'gap': 0.143,
        'gap_ci': '[11.2-17.5%]'
    },
    'RAD-DINO (n=26684)': {
        'auc': 0.905,
        'ap_sens': 0.909,
        'pa_sens': 0.657,
        'gap': 0.252,
        'gap_ci': '[22.6-27.9%]'
    },
    'BiomedCLIP (n=26684)': {
        'auc': 0.848,
        'ap_sens': 0.903,
        'pa_sens': 0.542,
        'gap': 0.361,
        'gap_ci': '[33.5-39.0%]'
    },
    'DenseNet-121 (n=26684)': {
        'auc': 0.813,
        'ap_sens': 0.806,
        'pa_sens': 0.449,
        'gap': 0.357,
        'gap_ci': '[32.9-38.7%]'
    }
}

print(f"\n{'Model':<35} {'AUC':>8} {'AP Sens':>10} {'PA Sens':>10} {'Gap':>10} {'95% CI':>18}")
print("-" * 95)
for model, vals in comparison.items():
    print(f"{model:<35} {vals['auc']:>8.3f} {vals['ap_sens']*100:>9.1f}% {vals['pa_sens']*100:>9.1f}% {vals['gap']*100:>9.1f}% {vals['gap_ci']:>18}")
print("-" * 95)
print("*Previous stratified sample - now replaced with full dataset evaluation")

print("\n*** ANALYSIS COMPLETE ***")
