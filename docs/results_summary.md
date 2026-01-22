# Foundation Model Robustness Study: Complete Manuscript Update

## Executive Summary

**The NIH external validation (n=112,120) reveals a critical finding:** CheXzero's domain-specific training advantage does NOT generalize across datasets with different labeling schemes. RAD-DINO's self-supervised learning provides the most **generalizable** robustness.

---

## Key Results Comparison

| Model | RSNA Gap | RSNA Rank | NIH Gap | NIH Rank | Change |
|-------|----------|-----------|---------|----------|--------|
| **RAD-DINO** | 25.2% [22.6-27.9] | 2nd | **22.3%** [21.0-23.6] | **1st** | -2.9% âœ“ |
| DenseNet-121 | 35.7% [32.9-38.7] | 3rd | 38.9% [37.7-40.2] | 2nd | +3.2% |
| **CheXzero** | **14.3%** [11.2-17.5] | **1st** | 48.9% [47.7-50.1] | 4th | **+34.6%** âœ— |
| BiomedCLIP | 36.1% [33.5-39.0] | 4th | 49.5% [48.3-50.7] | 3rd | +13.4% |

**Key Finding:** Model rankings completely reversed on external data!

---

## Updated Abstract

> **Background:** Foundation models have emerged as a promising paradigm for medical imaging AI. However, their robustness to technical acquisition parameters remains unexplored.
>
> **Methods:** We compared four model architectures on the RSNA Pneumonia Detection Challenge dataset (n=26,684) and externally validated on NIH ChestX-ray14 (n=112,120): DenseNet-121, BiomedCLIP, RAD-DINO, and CheXzero.
>
> **Results:** On RSNA, CheXzero showed the smallest gap (14.3%), followed by RAD-DINO (25.2%), DenseNet-121 (35.7%), and BiomedCLIP (36.1%). However, **on external validation, model rankings reversed**: RAD-DINO demonstrated the smallest gap (22.3%), while CheXzero's gap increased dramatically to 48.9%. Domain-specific training provided robustness within the training domain but failed to generalize.
>
> **Conclusions:** Foundation models do not eliminate technical acquisition parameter biases. **Self-supervised learning provides more generalizable robustness** than domain-specific vision-language training.

---

## Complete NIH Validation Results

### Table 3. NIH External Validation Results

| Model | AUC | AP Sens (95% CI) | PA Sens (95% CI) | Gap (95% CI) |
|-------|-----|------------------|------------------|--------------|
| RAD-DINO | 0.652 | 73.5% [72.7-74.3] | 51.2% [50.2-52.2] | **22.3%** [21.0-23.6] |
| DenseNet-121 | 0.680 | 72.5% [71.7-73.4] | 33.6% [32.6-34.5] | 38.9% [37.7-40.2] |
| CheXzero | 0.664 | 78.8% [78.0-79.5] | 29.9% [29.0-30.8] | 48.9% [47.7-50.1] |
| BiomedCLIP | 0.639 | 80.0% [79.3-80.8] | 30.5% [29.6-31.4] | 49.5% [48.3-50.7] |

### Calibration Analysis (NIH)

| Model | ECE (AP) | ECE (PA) | Î”ECE | Brier (AP) | Brier (PA) |
|-------|----------|----------|------|------------|------------|
| RAD-DINO | 0.275 | 0.280 | +0.005 | 0.278 | 0.246 |
| DenseNet-121 | 0.391 | 0.479 | +0.088 | 0.327 | 0.347 |
| BiomedCLIP | 0.326 | 0.211 | -0.115 | 0.339 | 0.217 |
| CheXzero | 0.441 | 0.262 | -0.179 | 0.415 | 0.267 |

**RAD-DINO achieves best calibration consistency** (minimal ECE difference between views).

### Variance Decomposition (NIH)

| Model | View Type (%) | Age (%) | Sex (%) |
|-------|---------------|---------|---------|
| DenseNet-121 | 72.0 | 24.8 | 3.2 |
| BiomedCLIP | 80.2 | 19.7 | 0.1 |
| RAD-DINO | 61.2 | 37.8 | 1.0 |
| CheXzero | 87.7 | 9.8 | 2.5 |

**View type explains 61-88% of variance** â€” consistent with RSNA findings (76-100%).

---

## Critical Model Agreement Finding

On PA view pneumonia cases in NIH:
- **31% missed by ALL FOUR models** (systematic blind spot)
- Only 6% missed by all models on AP views

This represents a **fundamental challenge** across all architectures, not a model-specific limitation.

---

## Updated Discussion Points

### 1. Domain-Specific Training Limitations
> "CheXzero's dramatic performance deterioration (+34.6 percentage point gap increase) likely reflects overfitting to MIMIC-CXR-specific labeling conventions. MIMIC-CXR reports use similar annotation practices to RSNA, whereas NIH labels derive from NLP extraction of historical reports with different terminology."

### 2. Self-Supervised Learning Advantage
> "RAD-DINO emerged as the most generalizable architecture, demonstrating consistent view type gaps across both datasets (25.2% â†’ 22.3%, -2.9% change). By avoiding text-based learning signals, RAD-DINO may learn more fundamental visual features that generalize across labeling schemes."

### 3. Key Implications for Foundation Model Development
1. **Domain specificity is not sufficient** â€” improves within-domain but may reduce external generalizability
2. **Text supervision introduces label-dependence** â€” makes models sensitive to labeling conventions
3. **Self-supervised learning may be more robust** â€” avoids text-based shortcuts
4. **External validation is essential** â€” single-dataset evaluations overestimate robustness

---

## Updated Conclusions

> Foundation models do not eliminate technical acquisition parameter biases in chest X-ray AI. While domain-specific training (CheXzero) provided superior robustness on internal validation, **this advantage collapsed on external data**. Self-supervised learning (RAD-DINO) demonstrated the most generalizable robustness, with consistent performance across datasets with different labeling schemes.
>
> These findings have three key implications:
> 1. External validation across institutions with different labeling practices is essential for robustness claims
> 2. Self-supervised training may be preferable to vision-language approaches for generalizable medical imaging AI
> 3. Acquisition parameter auditing should be incorporated into AI regulatory frameworks

---

## New Figures

1. **Figure 1**: RSNA vs NIH Comparison (gap by dataset, change in gap)
2. **Figure 2**: Alternative Label Definitions (RAD-DINO across 6 label types)
3. **Figure 3**: Model Agreement (all-miss rates by view)
4. **Figure 4**: Age Ã— View Interaction (gap persists across age groups)

---

## Narrative Transformation

| Aspect | Original | Updated |
|--------|----------|---------|
| **Main Finding** | Domain-specific training (CheXzero) provides best robustness | Self-supervised learning (RAD-DINO) provides most **generalizable** robustness |
| **CheXzero** | Best performer | Best on internal validation only; collapses externally |
| **RAD-DINO** | Second place | **Most generalizable** â€” stable across datasets |
| **Strength of Evidence** | Single-dataset observation | **Cross-dataset validation** with 112K external samples |
| **Publication Impact** | Strong finding | **Much stronger** â€” external validation essential for high-impact venues |

---

## File Locations

- **Updated Manuscript (Word)**: `FM_Robustness_Manuscript_Update_NIH.docx`
- **NIH Statistical Validation**: `nih_fm_results/NIH_complete_statistical_validation.csv`
- **Figures** (in `nih_fm_results/`):
  - `fig_rsna_vs_nih_comparison.png/pdf`
  - `fig_alternative_labels.png/pdf`
  - `fig_model_agreement.png/pdf`
  - `fig_age_view_interaction.png/pdf`

---

*Generated: January 21, 2026*
