# Foundation Model Robustness to Technical Acquisition Parameters in Chest X-Ray AI: A Multi-Architecture Comparative Study

## Study Protocol v1.0

**Principal Investigator:** Hayden Farquhar, MBBS MPHTM  
**Date:** January 18, 2026  
**Target Journal:** Nature Communications / Radiology: Artificial Intelligence

---

## 1. Executive Summary

This study examines whether modern foundation models (FMs) for chest radiograph analysis are more or less robust to technical acquisition parameter disparities (AP vs PA view) compared to traditional CNN architectures. Building on our prior work demonstrating that view type explains 69-87% of performance variance in DenseNet-121 models, we now ask: **Do foundation models inherit, amplify, or mitigate these acquisition parameter biases?**

This is the first systematic examination of FM robustness to acquisition parametersâ€”a critical gap given that the FairMedFM benchmark (NeurIPS 2024) evaluated 20+ foundation models for demographic bias but completely ignored technical imaging factors.

---

## 2. Background & Rationale

### 2.1 Key Findings from Prior Study
- View type (AP vs PA) explained **69-87%** of performance variance
- Age explained 5-30%, sex explained <2%
- PA view miss rates of 30-78% across all tested models
- True negative analysis (n=131,361) proved effect reflects learned image characteristics, not disease severity confounding
- AUC-sensitivity dissociation suggests calibration rather than discrimination failure

### 2.2 Gap in Literature
- No published study examines whether foundation models are more or less robust to AP/PA view differences
- FairMedFM benchmark (NeurIPS 2024) evaluates demographic bias but ignores acquisition parameters
- RAD-DINO paper notes the model was trained on data from only 3 countries, acknowledging potential population biasâ€”but view type robustness not examined
- Science Advances 2024 found foundation models show **worse** fairness gaps than traditional CNNs

### 2.3 Research Questions
1. **Primary:** Do foundation models exhibit similar, reduced, or amplified view type performance disparities compared to CNN baselines?
2. **Secondary:** Do foundation models show differential calibration across view types?
3. **Exploratory:** Does the training paradigm (language-supervised vs self-supervised) predict view type robustness?

---

## 3. Methods

### 3.1 Datasets

| Dataset | N | Pneumonia Prevalence | AP % | Source |
|---------|---|---------------------|------|--------|
| RSNA Pneumonia Challenge | 26,684 | 22.5% | 45.7% | Kaggle (public) |
| NIH ChestX-ray14 | 112,120 | 1.3% (infiltration) | 40.0% | NIH (public) |

Both datasets include view position metadata in DICOM headers.

### 3.2 Models

#### Foundation Models (Test Set)

| Model | Type | Training Data | Weights | Memory |
|-------|------|--------------|---------|--------|
| **BiomedCLIP** | Vision-Language | PMC-15M (15M biomedical image-text pairs) | HuggingFace | ~3GB |
| **CheXzero** | Vision-Language | MIMIC-CXR (377K CXR + reports) | Google Drive | ~2GB |
| **RAD-DINO** | Self-supervised | 5M+ radiographs (no text) | HuggingFace | ~2GB |
| **RAD-DINO-MAIRA-2** | Self-supervised | Extended RAD-DINO | HuggingFace | ~2GB |

#### Baseline Models (from prior study)

| Model | Type | Training Data |
|-------|------|--------------|
| DenseNet-All | Supervised CNN | Multi-dataset |
| DenseNet-RSNA | Supervised CNN | RSNA |
| DenseNet-NIH | Supervised CNN | NIH ChestX-ray14 |
| DenseNet-CheXpert | Supervised CNN | CheXpert |
| DenseNet-PadChest | Supervised CNN | PadChest |

### 3.3 Evaluation Framework

#### 3.3.1 Zero-Shot Evaluation (Foundation Models)

For vision-language models (BiomedCLIP, CheXzero):
```
Positive prompt: "chest x-ray showing pneumonia"
Negative prompt: "normal chest x-ray" / "chest x-ray without pneumonia"
```

For self-supervised models (RAD-DINO):
- Linear probe: Train single linear layer on frozen embeddings
- k-NN classification: Use embedding similarity

#### 3.3.2 Primary Outcome: View Type Performance Gap

For each model, calculate:
- Sensitivity (AP), Sensitivity (PA)
- View Gap = Sensitivity(AP) - Sensitivity(PA)
- Odds Ratio for missed diagnosis (PA vs AP)
- Variance decomposition: % explained by view type vs age vs sex

#### 3.3.3 Secondary Outcome: Calibration Analysis

For each view type:
- Expected Calibration Error (ECE) with 10 bins
- Maximum Calibration Error (MCE)
- Brier Score
- Reliability diagrams
- Temperature scaling optimization (global vs view-specific)

### 3.4 Statistical Analysis

- Bootstrap confidence intervals (n=1,000) for all effect estimates
- Permutation testing for significance
- Cohen's d for continuous score differences
- Multiple testing correction (Bonferroni, FDR)
- Cross-validation for stability assessment

### 3.5 Hypotheses

**H1 (Primary):** Foundation models will show view type performance gaps similar to or larger than CNN baselines, as they may encode view-specific features more strongly due to larger training data.

**H2 (Secondary):** Language-supervised models (BiomedCLIP, CheXzero) may show larger view type gaps than self-supervised models (RAD-DINO), as radiology reports rarely mention view type, creating a text-image misalignment.

**H3 (Calibration):** All models will show differential calibration by view type, with systematically higher confidence on AP views regardless of disease presence.

---

## 4. Implementation Plan

### 4.1 Phase 1: Environment Setup (Day 1-2)
- [ ] Set up Google Colab Pro environment
- [ ] Download and preprocess RSNA dataset
- [ ] Download and preprocess NIH dataset
- [ ] Install dependencies (open_clip, transformers, torchxrayvision)
- [ ] Download model weights

### 4.2 Phase 2: Foundation Model Inference (Day 3-7)
- [ ] Implement BiomedCLIP zero-shot inference
- [ ] Implement CheXzero zero-shot inference
- [ ] Implement RAD-DINO linear probe training
- [ ] Generate predictions stratified by view type
- [ ] Store all prediction scores for calibration analysis

### 4.3 Phase 3: CNN Baseline Replication (Day 8-9)
- [ ] Run torchxrayvision models on same test sets
- [ ] Verify replication of prior results
- [ ] Generate comparable predictions

### 4.4 Phase 4: Analysis (Day 10-14)
- [ ] Calculate view type gaps for all models
- [ ] Perform variance decomposition
- [ ] Conduct calibration analysis
- [ ] Generate bootstrap confidence intervals
- [ ] Create visualizations

### 4.5 Phase 5: Writing (Day 15-21)
- [ ] Draft methods section
- [ ] Create results tables and figures
- [ ] Write discussion
- [ ] Prepare supplementary materials

---

## 5. Expected Outputs

### 5.1 Main Tables

**Table 1:** Dataset Characteristics (reuse from prior study)

**Table 2:** View Type Performance Gap Across Architectures
| Model | Type | AP Sens | PA Sens | Gap | OR Miss | View Dom % |
|-------|------|---------|---------|-----|---------|------------|

**Table 3:** Calibration Metrics by View Type
| Model | ECE (AP) | ECE (PA) | Î”ECE | Optimal T (AP) | Optimal T (PA) |
|-------|----------|----------|------|----------------|----------------|

### 5.2 Main Figures

1. **Forest plot:** View type gap (95% CI) across all models, grouped by architecture type
2. **Variance decomposition:** Side-by-side comparison of FMs vs CNNs
3. **Calibration curves:** Reliability diagrams by view type for representative models
4. **True negative analysis:** Score distributions by view type (FMs vs CNNs)

### 5.3 Supplementary Materials

- S1: Detailed per-model performance metrics
- S2: Bootstrap distributions
- S3: Prompt engineering sensitivity analysis
- S4: k-NN vs linear probe comparison for RAD-DINO
- S5: Cross-validation results

---

## 6. Anticipated Challenges & Mitigations

| Challenge | Mitigation |
|-----------|------------|
| Memory constraints on Colab | Batch inference, model offloading |
| Zero-shot prompt sensitivity | Test multiple prompt templates, report sensitivity |
| Label noise (esp. NIH NLP labels) | Report results on both datasets; consistent with prior study |
| Linear probe overfitting | Early stopping, validation split, report k-NN as alternative |

---

## 7. Timeline

| Week | Activities |
|------|------------|
| 1 | Environment setup, data preprocessing, initial model inference |
| 2 | Complete all model inference, begin analysis |
| 3 | Complete analysis, begin manuscript drafting |
| 4 | Complete manuscript, internal review |

---

## 8. Ethical Considerations

- Both datasets are publicly available and de-identified
- No IRB approval required
- Code and analysis will be made publicly available
- Limitations regarding generalizability will be clearly stated

---

## 9. References

Key citations to include:
1. Prior study (Farquhar 2025/2026 - your manuscript)
2. RAD-DINO (PÃ©rez-GarcÃ­a et al., Nature Machine Intelligence 2025)
3. BiomedCLIP (Zhang et al., 2023)
4. CheXzero (Tiu et al., Nature Biomedical Engineering 2022)
5. FairMedFM benchmark (NeurIPS 2024)
6. FDA AI guidance (January 2025)

---

## 10. Appendix: Prompt Templates for Zero-Shot Evaluation

### BiomedCLIP
```python
positive_prompts = [
    "chest x-ray showing pneumonia",
    "chest radiograph with pneumonia",
    "pneumonia on chest x-ray",
    "this is a chest x-ray of pneumonia"
]
negative_prompts = [
    "normal chest x-ray",
    "chest x-ray without pneumonia",
    "healthy chest radiograph",
    "no pneumonia on chest x-ray"
]
```

### CheXzero
```python
# CheXzero uses specific format from training
positive_prompts = ["pneumonia", "consolidation", "infiltrate"]
negative_prompts = ["no pneumonia", "normal", "no acute disease"]
```

---

*Protocol Version 1.0 - January 18, 2026*
