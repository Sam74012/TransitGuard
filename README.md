# TransitGuard
### Multi-View Deep Learning for TESS Exoplanet Signal Vetting and Stellar Variability Classification

**TransitGuard** is an AI-assisted astrophysical signal classification project that investigates the use of multi-view deep learning to distinguish potential exoplanet transit signals from eclipsing binaries, other variable stars and low-variability control stars using photometric observations from NASA's Transiting Exoplanet Survey Satellite (TESS).

The project introduces **GLTFNet**, a custom three-branch neural-network architecture that combines global and local phase-folded light-curve representations with engineered astrophysical features. A hybrid GLTFNet–LightGBM ensemble is also investigated to improve classification performance and candidate prioritisation.

The project currently consists of a self-curated TESS pilot dataset, a data preprocessing and feature-engineering pipeline, model experimentation, comparative evaluation and preliminary stellar case studies.

> **Project Status:** Research Prototype / Ongoing Development

---

## 1. Scientific Motivation

The transit method is one of the principal techniques used to identify exoplanets. When a planet passes in front of its host star, it produces a small, periodic reduction in the observed stellar brightness. These changes are recorded as photometric time-series data known as **light curves**.

However, not every transit-like signal originates from a planet. Eclipsing binary systems can produce similar or deeper brightness reductions, while intrinsic stellar variability, instrumental systematics and observational noise can complicate signal interpretation.

Traditional algorithms such as Box Least Squares (BLS) can identify periodic transit-like signals, but distinguishing their astrophysical origins requires additional analysis.

TransitGuard explores whether combining multiple representations of stellar light curves with astrophysical and waveform-derived features can improve automated classification and prioritisation of promising planetary signals.

The primary objective is to develop a reproducible AI-assisted candidate-vetting pipeline that can support the analysis of large-scale TESS observations.

---

## 2. Project Objectives

- Develop a curated dataset of TESS stellar light curves using publicly available astronomical archives.
- Implement a preprocessing pipeline for quality filtering, detrending, periodic signal detection and phase folding.
- Develop GLTFNet, a custom multi-view neural-network architecture for astronomical time-series classification.
- Combine deep-learning representations with engineered astrophysical features.
- Evaluate a hybrid neural-network and gradient-boosting ensemble.
- Investigate classification reliability under observational noise and changing signal-to-noise conditions.
- Improve generalisation across TESS observing sectors and reduce observational biases.
- Prioritise potential planetary signals for further astronomical investigation.

---

## 3. Dataset Creation and Curation

An important component of this project is the independent curation of a pilot dataset using public astronomical observations and catalogues.

Instead of relying exclusively on an existing preprocessed classification dataset, the pipeline retrieves observational light curves, processes the photometric measurements and constructs multiple representations suitable for machine-learning experiments.

### Data Sources

| Source | Purpose |
|---|---|
| NASA MAST / TESS SPOC | Original TESS photometric light curves in FITS format |
| NASA Exoplanet Archive – TOI | TESS Objects of Interest and their catalogue dispositions |
| NASA Exoplanet Archive – False Positives | Sources currently used to construct the false-positive-labelled group |
| TESS-SVC | Catalogue of periodic variable stars |
| TESS Input Catalog (TIC) | Stellar parameters, including TESS magnitude and stellar radius |

### Dataset Composition

The current curated dataset contains **3,200 stellar light curves**, with 800 samples in each of four classes.

| Class | Samples | Description |
|---|---:|---|
| Planet Candidate | 800 | TOIs with CP, KP or PC dispositions |
| Eclipsing Binary | 800 | False-positive-labelled TOIs used as an eclipsing-binary/false-positive proxy |
| Other Variable | 800 | Periodic variable stars identified through TESS-SVC |
| No Signal | 800 | Selected low-variability control observations |
| **Total** | **3,200** | **Four balanced classes** |

The class balance is intentional and should not be interpreted as representing the actual population distribution of TESS observations.

### Dataset Availability

The curated dataset is publicly available on Kaggle:

**[Curated TESS Dataset for Spotting Exoplanets](https://www.kaggle.com/datasets/sampritidas123/curated-tess-dataset-for-spotting-exoplanets-2)**

### Dataset Representations

Each stellar observation is transformed into three model inputs:

| Input | Shape | Description |
|---|---|---|
| Global light curve | (2, 201) | Two-channel global phase-folded representation with 201 bins |
| Local light curve | (2, 61) | Two-channel transit-centred representation with 61 bins |
| Tabular features | (10) | Engineered astrophysical and statistical features |

The two channels represent unflattened and detrended light-curve measurements.

The model-training pipeline derives five additional waveform descriptors, resulting in a **15-dimensional feature vector**.

---

## 4. Data Preprocessing Pipeline

The data-curation pipeline is implemented using Python, Astropy, Lightkurve, Astroquery, NumPy, Pandas and SciPy.

The major preprocessing stages include:

1. **Observational data retrieval:** Retrieve TESS SPOC light-curve FITS files through NASA MAST.

2. **Quality filtering:** Apply the TESS quality bitmask, remove invalid measurements and retain finite, positive flux observations.

3. **Flux normalisation and outlier filtering:** Normalise the photometric flux and apply asymmetric sigma clipping to reduce extreme upward outliers while preserving transit-like downward variations.

4. **Segmented detrending:** Split observations around significant TESS data gaps and use quadratic Savitzky–Golay filtering to estimate and remove long-term trends.

5. **Periodic signal detection:** Apply a two-stage Box Least Squares (BLS) search over an initial period range of 0.5–13.5 days, using coarse and refined period grids.

6. **Dual-mask detrending:** Protect primary and opposite-phase eclipse regions during detrending to preserve relevant signal morphology.

7. **Phase folding and binning:** Construct global and transit-centred local light-curve representations using the detected period and transit epoch.

8. **Astrophysical feature extraction:** Calculate transit depth, fractional duration, BLS signal-to-noise ratio, odd-even depth differences, secondary eclipse characteristics, variability indicators and implied companion-radius estimates.

9. **Dataset construction:** Store the processed representations, numerical features, class labels and stellar metadata in compressed NumPy and CSV files.

### Dataset Integrity and Splitting

The dataset uses a TIC-grouped stratified splitting strategy based on `StratifiedGroupKFold`.

This ensures that observations associated with the same TESS Input Catalog identifier do not appear across training, validation and testing partitions.

| Split | Number of objects |
|---|---:|
| Training | 2,285 |
| Validation | 458 |
| Testing | 457 |
| **Total** | **3,200** |

This reduces object-level data leakage, although it does not eliminate sector-related distribution bias.

---

## 5. GLTFNet: Custom Multi-View Neural Network

**GLTFNet** is a custom neural-network architecture developed for this project.

It combines three complementary branches to learn from different representations of astronomical observations.

### Architecture Overview

The architecture consists of:

**1. Global Light-Curve Branch – 1D CNN**

Processes the global two-channel, 201-bin representation.

- Initial Conv1D layer: 2 to 32 channels, kernel size 7.
- Batch Normalisation, GELU activation and max pooling.
- Dilated Conv1D layer: 32 to 64 channels, kernel size 5 and dilation 2.
- Additional Conv1D layer with 64 channels and kernel size 3.
- Global average and maximum pooling.

This branch captures broader periodic morphology and the overall brightness behaviour of the observed star.

**2. Local Light-Curve Branch – Multi-Scale 1D CNN**

Processes the local two-channel, 61-bin representation.

- Parallel Conv1D filters with kernel sizes 3 and 7.
- Concatenation of the resulting multi-scale feature maps.
- Batch Normalisation, GELU activation and max pooling.
- Additional Conv1D layer with 64 channels and kernel size 5.
- Global average and maximum pooling.

The multi-scale design captures local signal morphology, including transit depth, shape and ingress/egress characteristics.

**3. Astrophysical Feature Branch – MLP**

Processes the 15-dimensional numerical feature vector.

It uses two fully connected layers:

- 15 to 64 neurons.
- 64 to 64 neurons.

Layer Normalisation, GELU activation and dropout are used for feature processing and regularisation.

### Feature Fusion and Classification

The outputs from the three branches are concatenated:

- Global CNN representation: 128 dimensions.
- Local CNN representation: 128 dimensions.
- Tabular MLP representation: 64 dimensions.

This creates a **320-dimensional fused representation**.

A fully connected classification head maps this representation through a 128-dimensional hidden layer to four output classes.

### Architecture Diagram

```mermaid
flowchart TD
    A["TESS Light Curve"] --> B["Global View<br/>2 × 201"]
    A --> C["Local View<br/>2 × 61"]
    D["Astrophysical Features<br/>15 Dimensions"] --> F["MLP Branch<br/>64 Dimensions"]

    B --> G["Global 1D CNN<br/>128 Dimensions"]
    C --> H["Multi-Scale Local 1D CNN<br/>128 Dimensions"]

    G --> I["Feature Fusion<br/>320 Dimensions"]
    H --> I
    F --> I

    I --> J["Fully Connected Classifier"]
    J --> K["Planet Candidate"]
    J --> L["Eclipsing Binary / FP"]
    J --> M["Other Variable"]
    J --> N["No Signal"]
```

---

## 6. Training Strategy and Additional Experiments

The model-training pipeline incorporates several techniques to improve robustness and classification reliability.

### Noise-Aware Training

Synthetic perturbations are applied to training observations, including:

- Gaussian noise injection with varying amplitudes.
- Random gaps in global light-curve representations.
- Corresponding attenuation of selected signal-to-noise-related features.
- Consistency regularisation between clean and perturbed predictions.

The training objective combines classification loss with a consistency loss between the predictions of clean and noise-augmented inputs.

### Additional Model Variants

The experiments include:

- Clean dual-view 1D-CNN ablation without noise augmentation.
- Noise-aware GLTFNet.
- Two-stage hierarchical GLTFNet with a specialised planet-versus-eclipsing-binary classification stage.
- GLTFNet–LightGBM probability ensemble.

### Hybrid Ensemble

LightGBM is trained independently on the 15-dimensional engineered feature set.

The neural-network and gradient-boosting predictions are combined through weighted probability averaging.

The selected configuration uses:

- GLTFNet: 75%
- LightGBM: 25%

### Calibration and Interpretability

Additional experiments include:

- Temperature-based probability calibration.
- Expected Calibration Error (ECE).
- Brier score.
- Selective classification and uncertainty-based triage.
- One-dimensional Grad-CAM for examining important light-curve regions.
- Individual stellar case studies.

---

## 7. Preliminary Experimental Results

The following results are obtained from the current TIC-grouped held-out test set of 457 objects.

| Model | Test Accuracy | Macro-F1 | Planet PR-AUC |
|---|---:|---:|---:|
| LightGBM baseline | 73.30% | 0.7309 | 0.6415 |
| Clean dual-view 1D-CNN | 75.05% | 0.7457 | 0.7051 |
| Noise-aware GLTFNet | 74.18% | 0.7410 | 0.6938 |
| **GLTFNet + LightGBM (75:25)** | **75.71%** | **0.7557** | **0.7268** |
| Hierarchical GLTFNet | 75.49% | 0.7510 | 0.7349 |

The selected GLTFNet–LightGBM configuration achieves:

- Accuracy: 75.71%
- Macro-F1: 0.7557
- Planet Candidate PR-AUC: 0.7268
- Planet Candidate precision: 0.6750
- Planet Candidate recall: 0.6983
- Expected Calibration Error: 0.0389
- Brier score: 0.3585

Compared with the LightGBM baseline, the selected hybrid achieves an improvement of approximately 2.41 percentage points in accuracy and 0.0248 in macro-F1.

The hierarchical variant achieves a higher Planet Candidate PR-AUC of 0.7349, illustrating a different precision-recall trade-off.

**Important:** These are preliminary results from the current dataset and evaluation split. They do not establish generalisation to unseen TESS sectors or independent astronomical surveys.

---

## 8. Current Limitations and Research Directions

The current implementation is a pilot system and has several limitations that motivate further development.

### 1. Sector-Distribution Bias

An initial sector-only audit revealed that a simple sector-to-majority-class lookup achieves 57.8% test accuracy, compared with 23.4% for always predicting the majority class.

This indicates that observing-sector distributions are strongly correlated with the current dataset labels.

The next iteration will investigate sector-balanced control selection, improved distribution matching and entirely held-out sector evaluation.

### 2. Catalogue Label Limitations

The current Planet Candidate group combines CP, KP and PC TOI dispositions. These include confirmed and known planets as well as planetary candidates.

The current Eclipsing Binary group is constructed using false-positive-labelled TOIs, which are not necessarily all eclipsing binaries.

Further catalogue verification and label refinement are required before treating these categories as definitive astrophysical ground truth.

### 3. Dataset Scale

The current 3,200-object dataset is a deliberately balanced pilot dataset and is not representative of the full TESS observation population.

Expansion to additional TESS sectors and independently curated observations is required.

### 4. Cross-Sector Generalisation

The current TIC-grouped split prevents the same stellar target from appearing across multiple partitions, but does not guarantee independent observing-sector distributions.

Sector-held-out testing and external validation are planned to assess robustness under different observational conditions.

### Planned Improvements

- Expand the dataset using additional TESS sectors.
- Improve class-label verification and control-star selection.
- Reduce observational-sector and stellar-brightness confounding.
- Evaluate on entirely unseen sectors.
- Investigate performance under varying signal-to-noise conditions.
- Improve calibration and uncertain-candidate triage.
- Develop a more scalable inference pipeline for larger astronomical datasets.

---

## 9. Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Machine Learning | LightGBM, Scikit-learn |
| Numerical Computing | NumPy, Pandas |
| Astronomy | Astropy, Lightkurve, Astroquery |
| Signal Processing | SciPy, BLS, Lomb–Scargle |
| Visualisation | Matplotlib |
| Data Sources | NASA MAST, NASA Exoplanet Archive, TESS-SVC |

---

## 10. Repository Structure

```text
TransitGuard/
├── notebooks/
│   ├── dataset_curation.ipynb
│   └── gltfnet_experiments.ipynb
├── results/
│   ├── case_studies/
│   │   ├── RIGHT_1_PLANET_TIC_453100296.png
│   │   ├── RIGHT_2_EB_TIC_1133072.png
│   │   ├── RIGHT_3_VARIABLE_TIC_132736769.png
│   │   ├── WRONG_1_TIC_437253811.png
│   │   └── WRONG_2_TIC_31054498.png
│   ├── eda/
│   │   ├── eda_1_class_templates.png
│   │   └── eda_2_feature_separations.png
│   └── evaluation-plots/
│       ├── all_models_confusion_matrices.png
│       ├── all_models_selective_triage.png
│       └── snr_robustness_all_models.png
└── README.md

```

The notebooks contain the current implementation of the data-curation pipeline, exploratory analysis, model training, evaluation and case studies. Additional modular scripts and documentation will be introduced as development progresses.

---

## 11. Reproducing the Experiments

### Dataset

Download the curated dataset from:

[Curated TESS Dataset on Kaggle](https://www.kaggle.com/datasets/sampritidas123/curated-tess-dataset-for-spotting-exoplanets-2)

The prepared dataset contains:

- `transits_tess.npz`
- `transits_metadata.csv`

The NumPy archive contains:

| Key | Description |
|---|---|
| `X_global` | Global light-curve tensors |
| `X_local` | Local light-curve tensors |
| `X_tab` | Curated astrophysical features |
| `y` | Numerical class labels |
| `split` | Train/validation/test assignments |
| `tic_id` | TESS Input Catalog identifiers |

### Environment

The notebooks use Python and the following major packages:

```bash
pip install numpy pandas matplotlib
pip install torch scikit-learn lightgbm
pip install astropy lightkurve astroquery scipy
pip install requests tqdm joblib
```

### Running the Notebooks

1. Download the dataset from Kaggle.
2. Open `notebooks/dataset_curation.ipynb` to inspect or reproduce the dataset-generation pipeline. This notebook retrieves observational data from NASA archives and requires internet access.
3. Open `notebooks/gltfnet_experiments.ipynb` to perform exploratory analysis, train the models and evaluate the experimental configurations.
4. Configure the dataset paths according to your execution environment. The current experimental notebook uses Kaggle input/output directories.

The notebooks represent the current research implementation; a fully packaged command-line training and inference pipeline is still under development.

---

## 12. Future Scope

TransitGuard is intended to evolve into a scalable astronomical signal-analysis and candidate-prioritisation framework.

Potential extensions include:

- Larger-scale multi-sector TESS analysis.
- External validation using independently curated astronomical observations.
- Improved physical and statistical feature extraction.
- Integration of additional stellar metadata and observational characteristics.
- More advanced uncertainty estimation and explainability.
- Extension to other photometric surveys, including Zwicky Transient Facility (ZTF) observations.
- GPU-accelerated processing and model training on High Performance Computing infrastructure.

The longer-term objective is to investigate how multi-view deep learning and astrophysical feature engineering can contribute to reliable, scalable analysis of astronomical time-series data.

---

## 13. Acknowledgements and Data Resources

This project uses publicly available astronomical observations and catalogues provided by:

- [NASA Transiting Exoplanet Survey Satellite (TESS)](https://science.nasa.gov/mission/tess/)
- [Mikulski Archive for Space Telescopes (MAST)](https://archive.stsci.edu/)
- [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/)
- [TESS-SVC](https://archive.stsci.edu/hlsp/tess-svc/)
- [TESS Input Catalog](https://mast.stsci.edu/)

The project is independently developed as an exploration of machine learning for observational astrophysics.

---

## Disclaimer

TransitGuard is an experimental research prototype. Its predictions represent machine-learning classifications of observed photometric signals, not independent astronomical confirmation of exoplanets.

Catalogue-derived labels, observational biases, dataset limitations and cross-sector generalisation require further investigation before the system can be considered suitable for scientific candidate validation.