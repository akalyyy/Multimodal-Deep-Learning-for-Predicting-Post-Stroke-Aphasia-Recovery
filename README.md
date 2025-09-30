# Multimodal-Deep-Learning-for-Predicting-Post-Stroke-Aphasia-Recovery
PyTorch CNN+MLP intermediate-fusion for post-stroke aphasia prediction with nested CV + SHAP/Grad-CAM.  Multimodal deep learning (MRI + clinical): intermediate-fusion CNN+MLP, cross-validated, with explainability.  Aphasia outcome prediction with a CNN (images) + MLP (tabular), SHAP/Grad-CAM, and leakage-safe CV.


# Multimodal Aphasia Prediction (CNN + MLP, PyTorch)

A clean, reproducible implementation of an **intermediate-fusion** deep learning model that
combines **MRI images** (Residual CNN) with **clinical tabular features** (MLP) to predict
post-stroke aphasia outcomes. Includes a leakage-safe **nested cross-validation** pipeline and
**explainability** via SHAP (on fused features) and Grad-CAM (on the image stream).

> **Why this repo?** Practical, research-grade template for multimodal classification:
> clear data handling, balanced training, rigorous evaluation, and interpretable outputs.

## Highlights
- **Architecture:** ResNet-18 image encoder → 256-D; MLP tabular encoder → 128-D; **concat → fusion MLP → logit**.
- **Training:** class-weighted BCE, SGD + momentum, early stopping, seeded & reproducible.
- **Evaluation:** nested CV (5×4), metrics (AUC, F1, balanced accuracy), thresholded predictions.
- **Explainability:** SHAP on the **fused representation** to compare image vs tabular contributions;
  Grad-CAM on the CNN to visualise lesion-relevant regions.
- **No data leakage:** per-fold scaling/imputation from **train only**, applied to val/test.
