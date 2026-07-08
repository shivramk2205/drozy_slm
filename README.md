# 🧠 DroZy-SLM — Explainable Multimodal Drowsiness Detection

A comprehensive drowsiness detection pipeline that combines **ECG (Electrocardiogram)** and **PPG (Photoplethysmography)** biosignals with **machine learning**, **deep learning**, and **LLM-powered explainability** for real-time fatigue monitoring.

## ✨ Key Features

- **📡 Real-time Data Collection** — Serial-based ECG/PPG acquisition from hardware sensors (Arduino/ADC)
- **🔧 Signal Preprocessing** — Causal filtering pipeline: notch (50 Hz), bandpass (0.5–35 Hz) for ECG, lowpass (8 Hz) for PPG, with robust median/IQR scaling
- **📊 HRV Feature Extraction** — Time-domain (RMSSD, SDNN, pNN50, HR) and frequency-domain (LF/HF ratio, PSD) analysis
- **🤖 Multi-Model Comparison** — SVM, KNN, Random Forest, XGBoost, LightGBM, Logistic Regression, ANN, CNN, and Transformer models
- **🧬 Subject-wise Evaluation** — StratifiedGroupKFold cross-validation to prevent data leakage across subjects
- **💡 Explainable AI (XAI)** — Attention-based CNN visualization + LLM-generated natural language explanations via Mistral (Ollama)
- **🔬 Multimodal Fusion** — Combined ECG-PPG transformer architecture for improved detection accuracy

## 🏗️ Project Structure

```
drozy_slm/
├── datacollection.py                # Serial ECG/PPG data acquisition
├── preprocess_and_build_npz.py      # Signal preprocessing & segmentation pipeline
├── create_matched_ppg_dataset.py    # PPG dataset alignment
├── build_dataset.py                 # Dataset construction utilities
├── build_multimodal_npz.py          # Multimodal NPZ builder
├── train_multimodal_groupkfold.py   # SVM + Transformer with GroupKFold CV
├── train_multimodal_models.py       # Multi-model multimodal training
├── compare_all_models.py            # Comprehensive model comparison
├── model_compare_subjectwise.py     # Subject-wise model benchmarking
├── train_subjectwise_svm_tuned.py   # Tuned SVM (subject-wise)
├── train_subjectwise_cnn.py         # CNN (subject-wise)
├── train_subjectwise_ann.py         # ANN (subject-wise)
├── train_subjectwise_rf.py          # Random Forest (subject-wise)
├── train_subjectwise_knn.py         # KNN (subject-wise)
├── train_subjectwise_logreg.py      # Logistic Regression (subject-wise)
├── train_subjectwise_xgb_lgbm.py    # XGBoost & LightGBM (subject-wise)
├── train_subjectwise_holdout.py     # Holdout evaluation
├── mistral_slm.py                   # Attention CNN + Mistral LLM explainability
├── train_slm.py                     # SLM training pipeline
├── flan.py                          # FLAN-T5 based explanation generation
├── pretrain_explainable_model.py    # Explainable model pretraining
├── predict_with_reasoning.py        # Inference with feature-based reasoning
├── pvt_svm_from_npz.py              # PVT + SVM pipeline
├── svm.py                           # Standalone SVM classifier
├── validate.py                      # Validation utilities
├── preprocess.py                    # Basic preprocessing
├── generate_ppg.py                  # Synthetic PPG generation
├── npz.py                           # NPZ inspection utilities
└── explanation_dataset.json         # Sample explanation data
```

## 🔧 Tech Stack

- **Languages:** Python
- **Deep Learning:** PyTorch (CNN, Transformer, ANN)
- **Machine Learning:** scikit-learn (SVM, KNN, Random Forest, Logistic Regression), XGBoost, LightGBM
- **Signal Processing:** SciPy (filtering, PSD, peak detection)
- **Data:** NumPy, Pandas
- **Visualization:** Matplotlib
- **LLM Explainability:** Ollama (Mistral)

## 🚀 Getting Started

### Prerequisites

```bash
pip install torch numpy scipy scikit-learn matplotlib pandas xgboost lightgbm joblib requests
```

### Data Collection

```bash
python datacollection.py
```

### Preprocessing

```bash
python preprocess_and_build_npz.py
```

### Training (Multimodal GroupKFold)

```bash
python train_multimodal_groupkfold.py
```

### Explainable Prediction (requires Ollama + Mistral)

```bash
ollama run mistral
python mistral_slm.py
```

## 📊 Models Evaluated

| Model | Type | Evaluation |
|-------|------|------------|
| SVM (RBF) | Classical ML | Subject-wise GroupKFold |
| KNN | Classical ML | Subject-wise GroupKFold |
| Random Forest | Ensemble | Subject-wise GroupKFold |
| XGBoost | Ensemble | Subject-wise GroupKFold |
| LightGBM | Ensemble | Subject-wise GroupKFold |
| Logistic Regression | Classical ML | Subject-wise GroupKFold |
| ANN | Deep Learning | Subject-wise GroupKFold |
| CNN (Attention) | Deep Learning | Subject-wise GroupKFold |
| Transformer | Deep Learning | Subject-wise GroupKFold |

## 📝 License

This project is for academic and research purposes.
