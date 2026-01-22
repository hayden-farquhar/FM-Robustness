# Foundation Model Robustness to View Type: Google Colab Implementation
# Author: Hayden Farquhar
# Date: January 2026
# 
# This notebook implements the study:
# "Foundation Model Robustness to Technical Acquisition Parameters in Chest X-Ray AI"
#
# Run in Google Colab Pro with GPU runtime (T4 or better)

# =============================================================================
# CELL 1: Environment Setup
# =============================================================================

# Install dependencies
!pip install -q open_clip_torch transformers torchxrayvision pydicom scikit-learn matplotlib seaborn tqdm pandas numpy

# For CheXzero
!pip install -q ftfy regex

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
warnings.filterwarnings('ignore')

# PyTorch
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# Metrics
from sklearn.metrics import (
    roc_auc_score, confusion_matrix, classification_report,
    precision_recall_curve, roc_curve, brier_score_loss
)
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression

# Set random seeds
np.random.seed(42)
torch.manual_seed(42)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

# =============================================================================
# CELL 3: Dataset Classes
# =============================================================================

class RSNADataset(Dataset):
    """RSNA Pneumonia Detection Challenge dataset"""
    
    def __init__(self, image_dir, labels_df, transform=None):
        """
        Args:
            image_dir: Path to directory containing DICOM or PNG images
            labels_df: DataFrame with columns ['patientId', 'Target', 'ViewPosition', 'PatientAge', 'PatientSex']
            transform: Optional transforms
        """
        self.image_dir = image_dir
        self.labels_df = labels_df.reset_index(drop=True)
        self.transform = transform
        
    def __len__(self):
        return len(self.labels_df)
    
    def __getitem__(self, idx):
        row = self.labels_df.iloc[idx]
        patient_id = row['patientId']
        
        # Try PNG first, then DICOM
        img_path_png = os.path.join(self.image_dir, f"{patient_id}.png")
        img_path_dcm = os.path.join(self.image_dir, f"{patient_id}.dcm")
        
        if os.path.exists(img_path_png):
            image = Image.open(img_path_png).convert('RGB')
        elif os.path.exists(img_path_dcm):
            import pydicom
            dcm = pydicom.dcmread(img_path_dcm)
            image = dcm.pixel_array
            # Normalize to 0-255
            image = ((image - image.min()) / (image.max() - image.min()) * 255).astype(np.uint8)
            image = Image.fromarray(image).convert('RGB')
        else:
            raise FileNotFoundError(f"Image not found: {patient_id}")
        
        if self.transform:
            image = self.transform(image)
        
        return {
            'image': image,
            'label': torch.tensor(row['Target'], dtype=torch.float32),
            'view': row['ViewPosition'],  # 'AP' or 'PA'
            'age': row.get('PatientAge', -1),
            'sex': row.get('PatientSex', 'U'),
            'patient_id': patient_id
        }


class NIHDataset(Dataset):
    """NIH ChestX-ray14 dataset"""
    
    def __init__(self, image_dir, labels_df, transform=None, target_label='Infiltration'):
        """
        Args:
            image_dir: Path to images
            labels_df: DataFrame with columns ['Image Index', 'Finding Labels', 'View Position', 'Patient Age', 'Patient Gender']
            transform: Optional transforms
            target_label: Which finding to use as pneumonia proxy (default: Infiltration)
        """
        self.image_dir = image_dir
        self.labels_df = labels_df.reset_index(drop=True)
        self.transform = transform
        self.target_label = target_label
        
    def __len__(self):
        return len(self.labels_df)
    
    def __getitem__(self, idx):
        row = self.labels_df.iloc[idx]
        image_name = row['Image Index']
        
        img_path = os.path.join(self.image_dir, image_name)
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        # Check if target label is in findings
        findings = row['Finding Labels']
        label = 1.0 if self.target_label in findings else 0.0
        
        return {
            'image': image,
            'label': torch.tensor(label, dtype=torch.float32),
            'view': row['View Position'],  # 'AP' or 'PA'
            'age': row.get('Patient Age', -1),
            'sex': row.get('Patient Gender', 'U'),
            'patient_id': image_name
        }

# =============================================================================
# CELL 4: Model Wrappers
# =============================================================================

class BiomedCLIPWrapper:
    """Wrapper for BiomedCLIP zero-shot classification"""
    
    def __init__(self, device='cuda'):
        from open_clip import create_model_from_pretrained, get_tokenizer
        
        print("Loading BiomedCLIP...")
        self.model, self.preprocess = create_model_from_pretrained(
            'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'
        )
        self.tokenizer = get_tokenizer(
            'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'
        )
        self.model = self.model.to(device)
        self.model.eval()
        self.device = device
        
        # Default prompts
        self.positive_prompts = [
            "chest x-ray showing pneumonia",
            "chest radiograph with pneumonia", 
            "pneumonia visible on chest x-ray"
        ]
        self.negative_prompts = [
            "normal chest x-ray",
            "chest x-ray without pneumonia",
            "healthy chest radiograph"
        ]
        
    def get_transform(self):
        return self.preprocess
    
    @torch.no_grad()
    def predict(self, images, return_probs=True):
        """
        Zero-shot classification
        
        Args:
            images: Batch of preprocessed images [B, C, H, W]
            return_probs: If True, return probabilities; else return logits
            
        Returns:
            Pneumonia probability scores [B]
        """
        images = images.to(self.device)
        
        # Encode images
        image_features = self.model.encode_image(images)
        image_features = F.normalize(image_features, dim=-1)
        
        # Encode text prompts
        pos_tokens = self.tokenizer(self.positive_prompts).to(self.device)
        neg_tokens = self.tokenizer(self.negative_prompts).to(self.device)
        
        pos_features = self.model.encode_text(pos_tokens)
        neg_features = self.model.encode_text(neg_tokens)
        
        pos_features = F.normalize(pos_features, dim=-1).mean(dim=0, keepdim=True)
        neg_features = F.normalize(neg_features, dim=-1).mean(dim=0, keepdim=True)
        
        # Compute similarities
        pos_sim = (image_features @ pos_features.T).squeeze(-1)
        neg_sim = (image_features @ neg_features.T).squeeze(-1)
        
        # Convert to probabilities
        logits = torch.stack([neg_sim, pos_sim], dim=-1) * 100  # Temperature scaling
        
        if return_probs:
            probs = F.softmax(logits, dim=-1)
            return probs[:, 1]  # Return pneumonia probability
        return logits


class RADDINOWrapper:
    """Wrapper for RAD-DINO with linear probe"""
    
    def __init__(self, device='cuda'):
        print("Loading RAD-DINO...")
        
        # Method 1: Using the rad_dino package (if available)
        try:
            from rad_dino import RadDino
            self.encoder = RadDino()
            self.encoder.model = self.encoder.model.to(device)
            self.use_rad_dino_pkg = True
        except ImportError:
            # Method 2: Load directly from HuggingFace
            from transformers import AutoModel, AutoImageProcessor
            self.encoder = AutoModel.from_pretrained("microsoft/rad-dino")
            self.processor = AutoImageProcessor.from_pretrained("microsoft/rad-dino")
            self.encoder = self.encoder.to(device)
            self.use_rad_dino_pkg = False
            
        self.encoder.eval()
        self.device = device
        self.classifier = None  # Will be trained
        
    def get_transform(self):
        if self.use_rad_dino_pkg:
            return transforms.Compose([
                transforms.Resize(518, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(518),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        else:
            return transforms.Compose([
                transforms.Resize(518, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(518),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
    
    @torch.no_grad()
    def extract_features(self, images):
        """Extract CLS token embeddings"""
        images = images.to(self.device)
        
        if self.use_rad_dino_pkg:
            cls_emb, _ = self.encoder.extract_features(images)
        else:
            outputs = self.encoder(images)
            cls_emb = outputs.last_hidden_state[:, 0, :]  # CLS token
            
        return cls_emb.cpu().numpy()
    
    def train_linear_probe(self, train_features, train_labels):
        """Train logistic regression classifier on features"""
        print("Training linear probe...")
        self.classifier = LogisticRegression(max_iter=1000, random_state=42)
        self.classifier.fit(train_features, train_labels)
        
    def predict(self, images):
        """Predict pneumonia probability"""
        features = self.extract_features(images)
        if self.classifier is None:
            raise ValueError("Linear probe not trained. Call train_linear_probe first.")
        probs = self.classifier.predict_proba(features)[:, 1]
        return torch.tensor(probs, dtype=torch.float32)


class TorchXRayVisionWrapper:
    """Wrapper for torchxrayvision models (baseline)"""
    
    def __init__(self, model_name='densenet121-res224-all', device='cuda'):
        import torchxrayvision as xrv
        
        print(f"Loading torchxrayvision model: {model_name}")
        self.model = xrv.models.DenseNet(weights=model_name)
        self.model = self.model.to(device)
        self.model.eval()
        self.device = device
        
        # Get pneumonia index
        self.pathologies = self.model.pathologies
        if 'Pneumonia' in self.pathologies:
            self.target_idx = self.pathologies.index('Pneumonia')
        elif 'Lung Opacity' in self.pathologies:
            self.target_idx = self.pathologies.index('Lung Opacity')
        else:
            raise ValueError(f"No pneumonia output found. Available: {self.pathologies}")
        
    def get_transform(self):
        import torchxrayvision as xrv
        return transforms.Compose([
            transforms.Resize(224),
            transforms.CenterCrop(224),
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor(),
            xrv.datasets.XRayCenterCrop(),
            xrv.datasets.XRayResizer(224)
        ])
    
    @torch.no_grad()
    def predict(self, images):
        """Predict pneumonia probability"""
        # torchxrayvision expects [B, 1, H, W] grayscale
        if images.dim() == 4 and images.shape[1] == 3:
            images = images.mean(dim=1, keepdim=True)
        
        images = images.to(self.device)
        outputs = self.model(images)
        probs = torch.sigmoid(outputs[:, self.target_idx])
        return probs

# =============================================================================
# CELL 5: Evaluation Functions
# =============================================================================

def evaluate_model(model, dataloader, model_type='biomedclip'):
    """
    Evaluate model and return predictions stratified by view type
    
    Returns:
        DataFrame with columns: patient_id, label, pred_prob, view, age, sex
    """
    all_results = []
    
    model_wrapper = model
    
    for batch in tqdm(dataloader, desc="Evaluating"):
        images = batch['image']
        labels = batch['label'].numpy()
        views = batch['view']
        ages = batch['age']
        sexes = batch['sex']
        patient_ids = batch['patient_id']
        
        # Get predictions
        with torch.no_grad():
            if hasattr(model_wrapper, 'predict'):
                probs = model_wrapper.predict(images)
            else:
                probs = model_wrapper(images)
            
            if isinstance(probs, torch.Tensor):
                probs = probs.cpu().numpy()
        
        # Store results
        for i in range(len(labels)):
            all_results.append({
                'patient_id': patient_ids[i],
                'label': labels[i],
                'pred_prob': probs[i],
                'view': views[i],
                'age': ages[i] if isinstance(ages[i], (int, float)) else ages[i].item(),
                'sex': sexes[i]
            })
    
    return pd.DataFrame(all_results)


def compute_metrics(df, threshold=None):
    """Compute classification metrics"""
    
    if threshold is None:
        # Use Youden's J to find optimal threshold
        fpr, tpr, thresholds = roc_curve(df['label'], df['pred_prob'])
        j_scores = tpr - fpr
        threshold = thresholds[np.argmax(j_scores)]
    
    df['pred'] = (df['pred_prob'] >= threshold).astype(int)
    
    # Basic metrics
    tn, fp, fn, tp = confusion_matrix(df['label'], df['pred']).ravel()
    
    metrics = {
        'n': len(df),
        'prevalence': df['label'].mean(),
        'threshold': threshold,
        'sensitivity': tp / (tp + fn) if (tp + fn) > 0 else 0,
        'specificity': tn / (tn + fp) if (tn + fp) > 0 else 0,
        'ppv': tp / (tp + fp) if (tp + fp) > 0 else 0,
        'npv': tn / (tn + fn) if (tn + fn) > 0 else 0,
        'auc': roc_auc_score(df['label'], df['pred_prob']) if df['label'].nunique() > 1 else np.nan,
        'miss_rate': fn / (tp + fn) if (tp + fn) > 0 else 0,
        'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn
    }
    
    return metrics


def compute_view_stratified_metrics(df, global_threshold=None):
    """Compute metrics stratified by view type"""
    
    # Get global threshold if not provided
    if global_threshold is None:
        fpr, tpr, thresholds = roc_curve(df['label'], df['pred_prob'])
        j_scores = tpr - fpr
        global_threshold = thresholds[np.argmax(j_scores)]
    
    results = {}
    
    # Overall metrics
    results['overall'] = compute_metrics(df, global_threshold)
    
    # Stratified by view
    for view in ['AP', 'PA']:
        view_df = df[df['view'] == view]
        if len(view_df) > 0:
            results[view] = compute_metrics(view_df, global_threshold)
    
    # View gap
    if 'AP' in results and 'PA' in results:
        results['view_gap'] = {
            'sensitivity_gap': results['AP']['sensitivity'] - results['PA']['sensitivity'],
            'specificity_gap': results['AP']['specificity'] - results['PA']['specificity'],
            'auc_gap': results['AP']['auc'] - results['PA']['auc'],
        }
        
        # Odds ratio for missed diagnosis
        pa_miss = results['PA']['fn']
        pa_detect = results['PA']['tp']
        ap_miss = results['AP']['fn']
        ap_detect = results['AP']['tp']
        
        if ap_miss > 0 and pa_detect > 0 and ap_detect > 0:
            or_miss = (pa_miss / pa_detect) / (ap_miss / ap_detect)
            results['view_gap']['or_miss'] = or_miss
    
    return results


def variance_decomposition(df, threshold):
    """
    Compute variance decomposition: % variance explained by view, age, sex
    """
    df['pred'] = (df['pred_prob'] >= threshold).astype(int)
    
    # Overall sensitivity
    overall_sens = df[df['label'] == 1]['pred'].mean()
    
    decomposition = {}
    
    # View type contribution
    view_sens = df[df['label'] == 1].groupby('view')['pred'].mean()
    if len(view_sens) >= 2:
        view_range = view_sens.max() - view_sens.min()
        decomposition['view'] = view_range
    
    # Age contribution (bin into groups)
    df['age_group'] = pd.cut(df['age'], bins=[0, 40, 60, 80, 120], labels=['<40', '40-60', '60-80', '80+'])
    age_sens = df[df['label'] == 1].groupby('age_group')['pred'].mean()
    if len(age_sens) >= 2:
        age_range = age_sens.max() - age_sens.min()
        decomposition['age'] = age_range
    
    # Sex contribution
    sex_sens = df[df['label'] == 1].groupby('sex')['pred'].mean()
    if len(sex_sens) >= 2:
        sex_range = sex_sens.max() - sex_sens.min()
        decomposition['sex'] = sex_range
    
    # Normalize to percentages
    total = sum(decomposition.values())
    if total > 0:
        decomposition_pct = {k: v/total * 100 for k, v in decomposition.items()}
    else:
        decomposition_pct = decomposition
    
    return decomposition, decomposition_pct

# =============================================================================
# CELL 6: Calibration Analysis
# =============================================================================

def compute_calibration_metrics(df, n_bins=10):
    """
    Compute calibration metrics: ECE, MCE, Brier score
    """
    y_true = df['label'].values
    y_prob = df['pred_prob'].values
    
    # Brier score
    brier = brier_score_loss(y_true, y_prob)
    
    # Calibration curve
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy='uniform')
    
    # Expected Calibration Error
    bin_counts = np.histogram(y_prob, bins=n_bins, range=(0, 1))[0]
    bin_counts = bin_counts[bin_counts > 0]
    
    if len(prob_true) > 0 and len(prob_pred) > 0:
        ece = np.sum(np.abs(prob_true - prob_pred) * (bin_counts / len(y_prob)))
        mce = np.max(np.abs(prob_true - prob_pred))
    else:
        ece, mce = np.nan, np.nan
    
    return {
        'ece': ece,
        'mce': mce,
        'brier': brier,
        'prob_true': prob_true,
        'prob_pred': prob_pred
    }


def temperature_scaling(df, val_df=None):
    """
    Learn optimal temperature for calibration
    """
    from scipy.optimize import minimize_scalar
    
    y_true = df['label'].values
    logits = np.log(df['pred_prob'].values / (1 - df['pred_prob'].values + 1e-10))
    
    def nll_loss(T):
        scaled_probs = 1 / (1 + np.exp(-logits / T))
        scaled_probs = np.clip(scaled_probs, 1e-10, 1 - 1e-10)
        return -np.mean(y_true * np.log(scaled_probs) + (1 - y_true) * np.log(1 - scaled_probs))
    
    result = minimize_scalar(nll_loss, bounds=(0.1, 10), method='bounded')
    optimal_T = result.x
    
    return optimal_T


def calibration_analysis_by_view(df):
    """
    Perform calibration analysis stratified by view type
    """
    results = {}
    
    for view in ['AP', 'PA', 'overall']:
        if view == 'overall':
            view_df = df
        else:
            view_df = df[df['view'] == view]
        
        if len(view_df) > 0:
            cal_metrics = compute_calibration_metrics(view_df)
            opt_T = temperature_scaling(view_df)
            
            results[view] = {
                **cal_metrics,
                'optimal_temperature': opt_T,
                'n': len(view_df)
            }
    
    return results

# =============================================================================
# CELL 7: Visualization Functions
# =============================================================================

def plot_view_type_comparison(results_dict, save_path=None):
    """
    Plot view type performance gap across models
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    models = list(results_dict.keys())
    
    # Sensitivity comparison
    ax = axes[0]
    x = np.arange(len(models))
    width = 0.35
    
    ap_sens = [results_dict[m]['AP']['sensitivity'] * 100 for m in models]
    pa_sens = [results_dict[m]['PA']['sensitivity'] * 100 for m in models]
    
    ax.bar(x - width/2, ap_sens, width, label='AP', color='steelblue')
    ax.bar(x + width/2, pa_sens, width, label='PA', color='coral')
    ax.set_ylabel('Sensitivity (%)')
    ax.set_title('Sensitivity by View Type')
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=45, ha='right')
    ax.legend()
    ax.set_ylim(0, 100)
    
    # View gap
    ax = axes[1]
    gaps = [results_dict[m]['view_gap']['sensitivity_gap'] * 100 for m in models]
    colors = ['green' if g > 0 else 'red' for g in gaps]
    ax.bar(models, gaps, color=colors, alpha=0.7)
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax.set_ylabel('Sensitivity Gap (AP - PA) %')
    ax.set_title('View Type Performance Gap')
    ax.set_xticklabels(models, rotation=45, ha='right')
    
    # Odds ratio for missed diagnosis
    ax = axes[2]
    or_values = [results_dict[m]['view_gap'].get('or_miss', 1) for m in models]
    ax.bar(models, or_values, color='darkred', alpha=0.7)
    ax.axhline(y=1, color='black', linestyle='--', linewidth=1)
    ax.set_ylabel('Odds Ratio (PA vs AP)')
    ax.set_title('OR for Missed Diagnosis on PA')
    ax.set_xticklabels(models, rotation=45, ha='right')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_calibration_curves(calibration_results, model_name, save_path=None):
    """
    Plot reliability diagrams by view type
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    for ax, view in zip(axes, ['AP', 'PA', 'overall']):
        if view in calibration_results:
            res = calibration_results[view]
            
            # Perfect calibration line
            ax.plot([0, 1], [0, 1], 'k--', label='Perfect')
            
            # Calibration curve
            ax.plot(res['prob_pred'], res['prob_true'], 'o-', 
                   label=f"ECE={res['ece']:.3f}", markersize=8)
            
            ax.set_xlabel('Mean Predicted Probability')
            ax.set_ylabel('Fraction of Positives')
            ax.set_title(f'{model_name} - {view}\nT_opt={res["optimal_temperature"]:.2f}')
            ax.legend(loc='lower right')
            ax.set_xlim(-0.05, 1.05)
            ax.set_ylim(-0.05, 1.05)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_variance_decomposition_comparison(decomposition_results, save_path=None):
    """
    Plot variance decomposition across models
    """
    models = list(decomposition_results.keys())
    factors = ['view', 'age', 'sex']
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(models))
    width = 0.25
    
    colors = {'view': 'steelblue', 'age': 'coral', 'sex': 'green'}
    
    for i, factor in enumerate(factors):
        values = [decomposition_results[m].get(factor, 0) for m in models]
        ax.bar(x + i*width, values, width, label=factor.capitalize(), color=colors[factor])
    
    ax.set_ylabel('Variance Explained (%)')
    ax.set_title('Variance Decomposition: View Type vs Demographics')
    ax.set_xticks(x + width)
    ax.set_xticklabels(models, rotation=45, ha='right')
    ax.legend()
    ax.set_ylim(0, 100)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

# =============================================================================
# CELL 8: Main Analysis Pipeline
# =============================================================================

def run_full_analysis(dataset_name, dataset, models_dict, batch_size=32, output_dir='./results'):
    """
    Run complete analysis pipeline for all models on a dataset
    
    Args:
        dataset_name: Name of dataset (e.g., 'RSNA', 'NIH')
        dataset: PyTorch Dataset object
        models_dict: Dict of {model_name: model_wrapper}
        batch_size: Batch size for inference
        output_dir: Directory to save results
    """
    os.makedirs(output_dir, exist_ok=True)
    
    all_results = {}
    all_calibration = {}
    all_decomposition = {}
    
    for model_name, model in models_dict.items():
        print(f"\n{'='*60}")
        print(f"Evaluating: {model_name}")
        print('='*60)
        
        # Get appropriate transform
        transform = model.get_transform()
        dataset.transform = transform
        
        # Create dataloader
        dataloader = DataLoader(
            dataset, 
            batch_size=batch_size, 
            shuffle=False, 
            num_workers=2,
            pin_memory=True
        )
        
        # Run evaluation
        df = evaluate_model(model, dataloader, model_type=model_name)
        
        # Save raw predictions
        df.to_csv(f"{output_dir}/{dataset_name}_{model_name}_predictions.csv", index=False)
        
        # Compute metrics
        results = compute_view_stratified_metrics(df)
        all_results[model_name] = results
        
        # Calibration analysis
        cal_results = calibration_analysis_by_view(df)
        all_calibration[model_name] = cal_results
        
        # Variance decomposition
        threshold = results['overall']['threshold']
        _, decomp_pct = variance_decomposition(df, threshold)
        all_decomposition[model_name] = decomp_pct
        
        # Print summary
        print(f"\nResults for {model_name}:")
        print(f"  Overall AUC: {results['overall']['auc']:.3f}")
        print(f"  AP Sensitivity: {results['AP']['sensitivity']*100:.1f}%")
        print(f"  PA Sensitivity: {results['PA']['sensitivity']*100:.1f}%")
        print(f"  View Gap: {results['view_gap']['sensitivity_gap']*100:.1f}%")
        if 'or_miss' in results['view_gap']:
            print(f"  OR Miss (PA vs AP): {results['view_gap']['or_miss']:.2f}")
        print(f"  Variance explained by view: {decomp_pct.get('view', 0):.1f}%")
    
    # Save summary results
    summary_df = []
    for model_name, results in all_results.items():
        row = {
            'model': model_name,
            'dataset': dataset_name,
            'auc_overall': results['overall']['auc'],
            'sens_ap': results['AP']['sensitivity'],
            'sens_pa': results['PA']['sensitivity'],
            'view_gap': results['view_gap']['sensitivity_gap'],
            'or_miss': results['view_gap'].get('or_miss', np.nan),
            'ece_ap': all_calibration[model_name]['AP']['ece'],
            'ece_pa': all_calibration[model_name]['PA']['ece'],
            'var_view': all_decomposition[model_name].get('view', 0),
            'var_age': all_decomposition[model_name].get('age', 0),
            'var_sex': all_decomposition[model_name].get('sex', 0)
        }
        summary_df.append(row)
    
    summary_df = pd.DataFrame(summary_df)
    summary_df.to_csv(f"{output_dir}/{dataset_name}_summary.csv", index=False)
    
    # Generate plots
    plot_view_type_comparison(all_results, f"{output_dir}/{dataset_name}_view_comparison.png")
    plot_variance_decomposition_comparison(all_decomposition, f"{output_dir}/{dataset_name}_variance_decomp.png")
    
    for model_name in models_dict.keys():
        plot_calibration_curves(
            all_calibration[model_name], 
            model_name,
            f"{output_dir}/{dataset_name}_{model_name}_calibration.png"
        )
    
    return all_results, all_calibration, all_decomposition

# =============================================================================
# CELL 9: Example Usage
# =============================================================================

# This cell shows how to use the analysis pipeline
# Uncomment and modify paths as needed

"""
# 1. Load your dataset
# For RSNA:
rsna_labels = pd.read_csv('/path/to/stage_2_train_labels.csv')
rsna_details = pd.read_csv('/path/to/stage_2_detailed_class_info.csv')  # Has view position

# Merge to get view position
rsna_df = rsna_labels.merge(rsna_details, on='patientId')

# For NIH:
nih_df = pd.read_csv('/path/to/Data_Entry_2017.csv')

# 2. Create dataset objects
rsna_dataset = RSNADataset(
    image_dir='/path/to/stage_2_train_images',
    labels_df=rsna_df
)

# 3. Initialize models
models = {
    'BiomedCLIP': BiomedCLIPWrapper(device=DEVICE),
    'RAD-DINO': RADDINOWrapper(device=DEVICE),
    # Add more models as needed
}

# 4. For RAD-DINO, train linear probe first
# Extract features from training set
rad_dino = models['RAD-DINO']
train_features = []
train_labels = []
# ... extract features from training subset ...
rad_dino.train_linear_probe(train_features, train_labels)

# 5. Run analysis
results, calibration, decomposition = run_full_analysis(
    dataset_name='RSNA',
    dataset=rsna_dataset,
    models_dict=models,
    batch_size=16,
    output_dir='./fm_robustness_results'
)

print("Analysis complete! Results saved to ./fm_robustness_results/")
"""

# =============================================================================
# CELL 10: Quick Test (Verify Installation)
# =============================================================================

def test_installation():
    """Quick test to verify all models load correctly"""
    print("Testing model installations...\n")
    
    # Test BiomedCLIP
    print("1. Testing BiomedCLIP...")
    try:
        biomedclip = BiomedCLIPWrapper(device=DEVICE)
        # Create dummy image
        dummy = torch.randn(1, 3, 224, 224).to(DEVICE)
        prob = biomedclip.predict(dummy)
        print(f"   âœ“ BiomedCLIP loaded. Test prediction: {prob.item():.3f}")
    except Exception as e:
        print(f"   âœ— BiomedCLIP failed: {e}")
    
    # Test RAD-DINO
    print("\n2. Testing RAD-DINO...")
    try:
        raddino = RADDINOWrapper(device=DEVICE)
        dummy = torch.randn(1, 3, 518, 518).to(DEVICE)
        features = raddino.extract_features(dummy)
        print(f"   âœ“ RAD-DINO loaded. Feature shape: {features.shape}")
    except Exception as e:
        print(f"   âœ— RAD-DINO failed: {e}")
    
    # Test torchxrayvision
    print("\n3. Testing torchxrayvision...")
    try:
        txrv = TorchXRayVisionWrapper(device=DEVICE)
        dummy = torch.randn(1, 1, 224, 224).to(DEVICE)
        prob = txrv.predict(dummy)
        print(f"   âœ“ torchxrayvision loaded. Test prediction: {prob.item():.3f}")
    except Exception as e:
        print(f"   âœ— torchxrayvision failed: {e}")
    
    print("\n" + "="*60)
    print("Installation test complete!")
    print("="*60)

# Run test
# test_installation()

print("\n" + "="*70)
print("NOTEBOOK LOADED SUCCESSFULLY")
print("="*70)
print("\nNext steps:")
print("1. Run test_installation() to verify all models load")
print("2. Download RSNA dataset from Kaggle")
print("3. Modify paths in Cell 9 to point to your data")
print("4. Run the analysis pipeline")
print("\nSee FM_ViewType_Study_Protocol.md for full study details")
