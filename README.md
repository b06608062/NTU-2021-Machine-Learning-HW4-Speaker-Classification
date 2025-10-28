# Speaker Classification

## Overview

This project focuses on **speaker classification** using **self-attention-based architectures** such as **Transformer** or **Conformer**, where each audio utterance—represented as a **mel-spectrogram feature sequence**—is classified into one of **600 speaker identities**.

**Dataset Summary**

- **Training**: 69,438 processed audio features with labels
- **Testing**: 6,000 processed audio features without labels
- **Labels**: 600 classes in total (each class represents a distinct speaker)

This work was part of the [ML2021 Spring – HW4 Kaggle Competition](https://www.kaggle.com/competitions/ml2021spring-hw4).

---

## Experiment Setup

### Data & Preprocessing

- **Split**: The training set was randomly split into **90% / 10%** portions for _train_ and _validation_ at the **utterance** level.
- **Input Representation**: 40-dimensional log-mel features per frame were preprocessed and stored as tensors per utterance.
- **Segmentation**:
  - **Train/Valid**: For utterances **longer than 128 frames**, segments were randomly cropped to **128**; for those **≤128**, the original length was kept and padded with `-20` during batching to align shapes within each batch.
  - **Test**: The **entire sequence** was fed per utterance without cropping (batched with default stacking behavior during inference).

### Model Architecture

We adopted a **two-layer Conformer backbone**, consisting of Macaron-FFN, multi-head self-attention, and a convolution module, followed by **Self-Attention Pooling (SAP)** and an **Additive Margin Softmax (AM-Softmax)** classification head.

![This is an image](./cf_arch.png)

![This is an image](./cf_conv.png)

### Hyperparameters

- **Steps**: `200000`
- **Batch Size**: `32`
- **Learning Rate**: `1e-3`
- **Optimizer**: `AdamW`
- **Scheduler**: linear warm-up → cosine decay
- **Loss Function**: `CrossEntropyLoss` (on AM-Softmax logits)

---

## Techniques Used

### Self-Attention Pooling (SAP)

Learned per-frame attention weights to compute a content-aware utterance embedding, outperforming simple mean pooling on variable-length speech.

### Additive Margin Softmax (AM-Softmax)

Applied an additive margin **m** to the target class logit and rescaled by **s**, encouraging larger inter-class separation and tighter intra-class clustering.

![This is an image](./am_softmax.png)

### Conformer Blocks

Used two stacked **Conformer** blocks combining macaron-style FFNs, multi-head self-attention, and depthwise separable convolutions for strong local–global modeling on mel sequences.

### Learning Rate Scheduling

**Warmup + Cosine Decay** stabilized early training while enabling long-step convergence (200k steps) without manual retuning.

> LR curve visualization:

![This is an image](./lr_curve.png)

### Checkpointing & Validation

- Validated every fixed number of steps and tracked **best validation accuracy**.
- Saved the **best checkpoint** and periodically took snapshots for recovery.

---

## Results

| Version | Backbone                     | Pooling       | Head           | Train Steps |     Private |      Public |
| ------: | ---------------------------- | ------------- | -------------- | ----------- | ----------: | ----------: |
|      v0 | TransformerEncoderLayer (×1) | Mean          | Linear         | 70k         |     0.80888 |     0.82380 |
|      v1 | TransformerEncoderLayer (×1) | **Self-Attn** | Linear         | 70k         |     0.86055 |     0.85595 |
|      v2 | TransformerEncoderLayer (×1) | Self-Attn     | **AM-Softmax** | 70k         |     0.90666 |     0.91166 |
|      v3 | **ConformerBlock ×2**        | Self-Attn     | AM-Softmax     | 70k         |     0.97055 |     0.96738 |
|      v4 | ConformerBlock ×2            | Self-Attn     | AM-Softmax     | **200k**    | **0.97722** | **0.97523** |
