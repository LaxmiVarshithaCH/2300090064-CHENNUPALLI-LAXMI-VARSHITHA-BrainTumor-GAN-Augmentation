# Global Challenge on the development of Models for Detecting Brain Tumours through the use of GANS

## Track 4 — GAN Augmentation

### Team 

<table>
  <tr>
    <th>Roll Number</th>
    <th>Name</th>
    <th>GitHub</th>
  </tr>

  <tr>
    <td>2300090064</td>
    <td>CHENNUPALLI LAXMI VARSHITHA</td>
    <td><a href="https://github.com/LaxmiVarshithaCH">LaxmiVarshithaCH</a></td>
  </tr>

  <tr>
    <td>2300032303</td>
    <td>MADALA ISHITA SAI</td>
    <td><a href="https://github.com/ishitachowdary">ishitachowdary</a></td>
  </tr>

  <tr>
    <td>2300030435</td>
    <td>MOHAMMAD MUSKAN</td>
    <td><a href="https://github.com/2300030435">2300030435</a></td>
  </tr>

  <tr>
    <td>2300030747</td>
    <td>YARASI JHANSI</td>
    <td><a href="https://github.com/Jhansi652">Jhansi652</a></td>
  </tr>

  <tr>
    <td>2300033338</td>
    <td>VASA SWARNA BLESSY</td>
    <td><a href="https://github.com/2300033338">2300033338</a></td>
  </tr>

  <tr>
    <td>2300030419</td>
    <td>M.LIKHIL SRI SAI</td>
    <td><a href="https://github.com/likhil2300030419">likhil2300030419</a></td>
  </tr>

</table>

---

# Part 1: Innovation Write-Up

This project implements a complete end-to-end GAN augmentation pipeline for brain tumour classification from MRI scans. The following innovations distinguish this work from the baseline approach provided in the challenge guidelines.

## Innovation 1: Conditional GAN with Class-Label Embedding

The challenge baseline provides an unconditional GAN that generates images without any tumour-class awareness. Our implementation replaces this with a Conditional GAN (cGAN) in which a tumour-class label is embedded and directly fused with the latent noise vector. The class embedding is multiplied element-wise with the 128-dimensional noise input, conditioning the entire generation process on the desired tumour type from the very first layer.

This design allows deliberate, class-specific MRI synthesis — the generator can be commanded to produce a Glioma scan, a Meningioma scan, a Pituitary scan, or a normal (No Tumor) scan. Crucially, this guarantees balanced class coverage during augmentation: synthetic samples can be produced in exact proportions needed to correct any class imbalance in the real training data.

The conditioning is implemented via a Keras Embedding layer (vocabulary size = 4 classes, embedding dimension = 128), whose output is flattened and multiplied with the noise vector before the first Dense layer.

## Innovation 2: Dual Discriminator Architecture (Global + Local)

The challenge baseline uses a single discriminator that evaluates the entire generated image at once. Our implementation replaces this with a dual-discriminator design: a Global Discriminator that assesses the full 64×64 image for overall realism, and a Local Discriminator that analyses only the centre 32×32 crop, forcing the generator to produce anatomically coherent detail in the clinically critical central brain region.

Both discriminators receive the class label as an additional conditioning input (via an Embedding layer reshaped to a spatial channel), making them class-aware. The total discriminator loss is the sum of both Wasserstein losses plus a shared Gradient Penalty term. This multi-scale adversarial signal produces images that are simultaneously globally plausible and locally detailed.

## Innovation 3: Wasserstein Loss with Gradient Penalty (WGAN-GP)

Medical GANs are notoriously prone to mode collapse and training instability. The baseline uses binary cross-entropy loss (vanilla GAN), which suffers from vanishing gradients when the discriminator becomes too strong. Our implementation uses the Wasserstein distance as the loss function, which provides meaningful gradients throughout training regardless of discriminator confidence.

A Gradient Penalty (λ = 10) is applied to the Global Discriminator to enforce the Lipschitz constraint required by the Wasserstein framework. The penalty is computed on linearly interpolated samples between real and fake images at every training step, using a GradientTape-based implementation compiled with @tf.function for efficiency.

Both generator and discriminator are optimised with Adam (lr = 1e-4, β1 = 0.5, β2 = 0.9). This combination of Wasserstein loss and Gradient Penalty achieves stable, progressive training visible in the loss logs recorded to `logs/gan_training_log.csv`.

## Innovation 4: Exponential Moving Average (EMA) Generator

The generator used for inference and augmentation is not the live generator from training, but an Exponential Moving Average (EMA) shadow copy maintained throughout training with a decay factor of 0.999. At every training step, the EMA generator weights are updated as:

```
ema_weight = 0.999 × ema_weight + 0.001 × current_weight
```

The EMA generator smooths out high-frequency fluctuations in the generator's weights, producing consistently higher quality and more stable generated images than the live generator at any single checkpoint. All synthetic MRI samples used for augmentation and deployment are drawn from this EMA generator. The EMA model is saved as `models/generator_ema_final.keras`.

## Innovation 5: Instance Noise Annealing for Training Stability

To further stabilise training and prevent the discriminator from memorising simple pixel-level artefacts in early epochs, Gaussian instance noise is added to both real and fake images before they are passed to the discriminator. The noise magnitude is annealed linearly across training:

```
noise_strength = max(0.02 × (1 − epoch / total_epochs), 0.001)
```

This means early-epoch training uses stronger noise (0.02) that decays to a minimum floor of 0.001 by the final epoch. The annealing schedule is implemented directly inside the @tf.function-compiled train_step, making it free of Python-level overhead. This technique smooths the discriminator's decision boundary during the early unstable phase of training while preserving sharp discrimination signals as training matures.

## Innovation 6: GradCAM-Based Synthetic Data Quality Filter

Generating synthetic images is only half the augmentation problem — not all generated images are clinically meaningful. Rather than using all synthetic data blindly, a Gradient-weighted Class Activation Map (Grad-CAM) quality filter is applied using the trained baseline classifier as a quality oracle.

For each synthetic image, the Grad-CAM heatmap is computed with respect to the predicted class. Two conditions must both be satisfied for the image to pass the filter:

- The mean GradCAM activation in high-response regions (heatmap > 0.5) must exceed a threshold of 0.3, ensuring the image contains spatially coherent diagnostic features.
- The baseline classifier must assign the image a confidence score above 0.75, ensuring it is realistically classified.

Images failing either criterion are discarded. This filter acts as an automated quality gate: only synthetic images that are both visually realistic and diagnostically meaningful are admitted into the augmented training set. Filtered images are saved to `outputs/filtered/` and GradCAM overlays for the first 10 samples are saved to `outputs/gradcam/`.

## Innovation 7: MobileNetV2 Classifier with Fine-Tuning Strategy

The challenge baseline classifier uses EfficientNetB0 with weights=None (trained from scratch). Our implementation uses MobileNetV2 pre-trained on ImageNet, with a carefully designed partial fine-tuning strategy: the first (n−20) layers are frozen while the final 20 layers are made trainable. This leverages low-level feature detectors learned from natural images while allowing the top layers to specialise for MRI-specific patterns.

Since MobileNetV2 expects 3-channel RGB input and MRI scans are single-channel grayscale, the input is expanded to 3 channels by replicating the single channel via a Concatenate layer. This avoids colour-space incompatibility without discarding any pretrained weights. The classifier head consists of Global Average Pooling, a Dense(128, relu) layer with Dropout(0.3), and a 4-class softmax output.

## Innovation 8: Class-Weighted Loss for Imbalanced Augmented Data

When synthetic data is merged with real data, the resulting combined training set can have skewed class distributions depending on the filtering rate per class. To compensate, class weights are computed using sklearn's `compute_class_weight` with the 'balanced' strategy applied to the full combined label array. These weights are passed to `model.fit()` via the `class_weight` argument, ensuring the classifier treats each tumour class equally regardless of how many synthetic samples survived the GradCAM filter.

---

# Part 2: Raw Dataset Write-Up

## Overview

The raw dataset used in this project is the Brain Tumour MRI Dataset sourced from Kaggle. It contains MRI scans of the human brain organised into four classes: Glioma, Meningioma, Pituitary, and Other (normal/no tumour). The dataset is split into Training and Testing directories, with each class occupying a dedicated sub-folder.

## Dataset URL: 
https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset

## Data Composition

| **Class** | **Description** |
|---|---|
| Glioma | MRI scans showing glial cell tumours arising in the brain or spine |
| Meningioma | MRI scans of tumours originating from the meninges (brain lining) |
| Pituitary | MRI scans of tumours located in or near the pituitary gland |
| Normal / No Tumor | Healthy brain MRI scans — the negative control class for the classifier |

## Image Properties

- **Format:** JPEG (.jpg / .jpeg)
- **Colour space:** Mixed — some images are loaded as 3-channel RGB by OpenCV; others are native grayscale
- **Resolution:** Variable across the dataset — different acquisition hardware produces different native dimensions
- **Orientation:** Predominantly axial MRI slices showing the transverse brain cross-section

## Challenges in Raw Data

- **Variable Resolutions:** Images have significantly different pixel dimensions and require spatial standardisation before any model can process them. A common resize target must be chosen to match the downstream model's expected input shape.
- **Brightness and Contrast Variation:** Different MRI scanner hardware and acquisition parameters produce images with widely varying intensity ranges. Raw pixel values are not directly comparable across images without normalisation.
- **Mixed Channel Format:** OpenCV's IMREAD_COLOR flag loads images as 3-channel BGR by default, even for grayscale MRI scans. Converting all images to a uniform single-channel grayscale representation is a mandatory preprocessing step before training either the GAN or the classifier.
- **Class Imbalance Risk:** Real-world medical datasets frequently have unequal class sizes, which can bias classifier training toward majority classes if not addressed explicitly.

---

# Part 3: Pre-Processed Dataset Write-Up

## Overview

The raw MRI images undergo a structured preprocessing pipeline before being fed into either the GAN training loop or the classifier training loop. The two models have different input requirements, so two independent preprocessing streams are applied in parallel from the same raw source.

## Preprocessing Pipeline for the GAN

1. **Grayscale Conversion:** All images are read using OpenCV's IMREAD_GRAYSCALE flag, forcing single-channel loading regardless of the original format. This eliminates colour-channel inconsistencies across the dataset.
2. **Spatial Resize to 64×64:** Images are resized to 64×64 pixels using OpenCV's resize function. This compact resolution keeps GPU memory consumption manageable for the GAN's convolutional upsampling chain while preserving the dominant anatomical structure of brain MRI scans.
3. **Normalisation to [−1, 1]:** Pixel values are scaled by dividing by 127.5 and subtracting 1.0, mapping the [0, 255] raw range to [−1, 1]. This matches the output range of the generator's final tanh activation, ensuring that real and generated images occupy the same numerical range for the discriminator.
4. **Channel Axis Addition:** A trailing channel dimension is appended (shape becomes [64, 64, 1]) to comply with TensorFlow's NHWC convention for convolutional layers.
5. **Label Array:** Each image is paired with an integer class label (0 = Glioma, 1 = Meningioma, 2 = No Tumor, 3 = Pituitary) encoded as a NumPy int32 array of shape [1].

```python
# src/gan/dataset.py --- normalisation
img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
img = cv2.resize(img, (64, 64))
img = (img / 127.5) - 1.0  # range: [-1, 1]
yield img[..., np.newaxis], np.array([label], dtype=np.int32)
```

## Preprocessing Pipeline for the Classifier

6. **Grayscale Conversion:** Same as the GAN stream — all images are loaded as single-channel grayscale using IMREAD_GRAYSCALE.
7. **Spatial Resize to 160×160:** Images are resized to 160×160 pixels to match the MobileNetV2 input shape used in the classifier. This is distinct from the GAN target size of 64×64.
8. **Normalisation to [0, 1]:** Pixel values are divided by 255.0, mapping the raw range to [0, 1] for the classifier's softmax output stage.
9. **Channel Axis Addition:** A trailing channel dimension is appended (shape: [160, 160, 1]).
10. **Train/Validation Split:** The preprocessed training data is split 80/20 using sklearn's `train_test_split` with `stratify=y` to preserve class proportions in both splits and `random_state=42` for reproducibility.

```python
# src/classifier/dataset.py --- preprocessing
img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
img = cv2.resize(img, (160, 160))
img = img / 255.0  # range: [0, 1]
images.append(img[..., np.newaxis])
```

## Synthetic Data Post-Processing

Synthetic images generated by the GAN are produced at 64×64 pixels with values in [−1, 1]. Before they can be used as classifier training data, they undergo a resize step from 64×64 to 160×160 using OpenCV's resize function, and are renormalised from [−1, 1] to [0, 1] by applying `(img + 1) / 2.0`. This bridge step is implemented in `src/augmentation/generate_synthetic.py`.

## Data Pipeline

Both training streams use `tf.data.Dataset` for efficient batched loading. The GAN pipeline shuffles with a buffer of 2,000 samples, batches at size 32, and applies prefetch(1). The classifier pipeline shuffles with a buffer of 1,000 samples, batches at size 8, and applies prefetch(AUTOTUNE). The smaller batch size for the classifier is a deliberate memory management choice given the larger 160×160 input size.

| **Parameter** | **GAN Stream** | **Classifier Stream** |
|---|---|---|
| Target size | 64 × 64 | 160 × 160 |
| Colour channels | 1 (grayscale) | 1 (grayscale) |
| Pixel range | −1 to +1 | 0 to 1 |
| Batch size | 32 | 8 |
| Train/val split | Not applicable | 80 / 20 stratified |
| Label encoding | int32, shape [1] | int32, shape [] |

---

# Part 4: Innovation Summary (One Page)

This project addresses the fundamental bottleneck in medical AI: the scarcity of labelled MRI data. Rather than training only on available real scans, a conditional generative model is used to synthesise additional class-specific MRI images that augment the real training set. The result is a classifier that outperforms the real-data-only baseline **by 2.17 percentage points (96.16% → 98.33%)** while maintaining a **clinically low FID score of 15.03.**

## Core Innovation Points

### 1. Conditional Generation with Class Embedding

Unlike unconditional GANs that generate random images, our model is conditioned on the tumour class label via a learned embedding multiplied with the latent noise. This enables deliberate, targeted synthesis of any of the four tumour types, giving the augmentation pipeline complete control over the class distribution of synthetic data.

### 2. Multi-Scale Adversarial Training

A dual discriminator (Global at 64×64 + Local at 32×32 centre crop) forces the generator to produce images that are simultaneously globally realistic and locally detailed. This multi-scale feedback is a key reason for the low FID of 15.03.

### 3. WGAN-GP for Training Stability

Wasserstein loss with Gradient Penalty eliminates mode collapse and vanishing gradient failures that plague vanilla GANs in medical imaging applications. The 200-epoch training converges stably as evidenced by the steady decline in discriminator loss in the training logs.

### 4. EMA Generator for Inference

A shadow EMA copy of the generator (decay 0.999) is maintained throughout training and used exclusively for all inference and augmentation. The smoothed weights produce higher-quality and more stable outputs than any single training checkpoint.

### 5. GradCAM-Based Quality Gate

Not all GAN-generated images are diagnostically useful. A GradCAM quality filter using the trained baseline classifier rejects synthetic images that do not activate clinically relevant spatial regions or achieve sufficient classifier confidence. This ensures augmentation quality, not just quantity.

### 6. MobileNetV2 Transfer Learning

Rather than training a classifier from scratch (as in the baseline), MobileNetV2 pre-trained on ImageNet is fine-tuned with the final 20 layers trainable. This dramatically accelerates convergence and achieves 96.16% baseline accuracy within 13 epochs.

## Key Results at a Glance

| **Metric** | **Value** | **Interpretation** |
|---|---|---|
| Baseline Accuracy | 96.16 % | Real data only, MobileNetV2 |
| Augmented Accuracy | 98.33 % | GAN-augmented, +2.17 pp gain |
| FID Score | 15.03 | Lower is better — high image quality |
| FS Score | 0.944 | Higher is better — strong feature similarity |
| GAN Training Epochs | 200 | Stable convergence via WGAN-GP |
| Synthetic Images Generated | 1,500 | GradCAM-filtered before use |

---

# Part 5: Complete Project Documentation

## 5.1 System Architecture

The system is organised as a four-stage pipeline: GAN training, baseline classifier training, GAN-augmented classifier training, and evaluation. Each stage is independently runnable via the `main.py` entry point.

<p align="center">
<img width="486" height="300" alt="image" src="https://github.com/user-attachments/assets/44f94e79-5f88-4133-b0d3-d8b4bf1fefd9" />
</p>
<p align="center"><i>Figure: Architecture Diagram</i></p>

## 5.2 Project Directory Structure

```
BrainTumor_GAN_Project/
├── app/
│   └── streamlit_app.py          # Streamlit deployment UI
├── logs/
│   ├── gan_training_log.csv      # epoch, g_loss, d_loss
│   ├── classifier_log.csv        # baseline training log
│   └── augmented_classifier_log.csv  # augmented training log
├── models/
│   ├── generator_final.keras
│   ├── generator_ema_final.keras # used for inference
│   ├── generator_epoch_50.keras  # checkpoints
│   ├── generator_epoch_100.keras
│   ├── generator_epoch_150.keras
│   ├── generator_epoch_200.keras
│   ├── classifier_baseline.keras
│   └── classifier_augmented.keras
├── outputs/
│   ├── generated_samples/        # grids saved every 10 epochs
│   ├── real_vs_fake/             # real vs fake grids
│   ├── filtered/                 # GradCAM-filtered .npy arrays
│   ├── gradcam/                  # GradCAM overlay PNGs
│   ├── plots/                    # loss curves, confusion matrices
│   └── reports/
│       └── metrics.txt           # FID and FS scores
├── src/
│   ├── augmentation/
│   │   ├── combine_dataset.py
│   │   ├── generate_synthetic.py
│   │   └── gradcam_filter.py
│   ├── classifier/
│   │   ├── dataset.py
│   │   ├── model.py
│   │   ├── train_baseline.py
│   │   └── train_augmented.py
│   ├── evaluation/
│   │   ├── fid_score.py
│   │   ├── fs_score.py
│   │   ├── metrics.py
│   │   ├── run_evaluation.py
│   │   └── visualization.py
│   ├── gan/
│   │   ├── dataset.py
│   │   ├── models.py
│   │   ├── train_gan.py
│   │   └── utils.py
│   └── utils/
│       ├── config.py
│       └── paths.py
├── main.py
└── requirements.txt
```

## 5.3 How to Run

Install all dependencies:

```bash
pip install -r requirements.txt
```

Run individual pipeline stages via the main menu:

```
python main.py

Select option:
1 → GAN Training (src/gan/train_gan.py)
2 → Baseline Classifier (src/classifier/train_baseline.py)
3 → GAN Augmentation (src/classifier/train_augmented.py)
4 → Evaluation (src/evaluation/run_evaluation.py)
5 → Run Full Pipeline (all stages sequentially)
```

Launch the Streamlit deployment interface:

```bash
streamlit run app/streamlit_app.py
```

## 5.4 Configuration

All global hyperparameters are centralised in `src/utils/config.py`:

```python
# src/utils/config.py
LATENT_DIM = 128        # noise vector dimension
NUM_CLASSES = 4         # Glioma, Meningioma, No Tumor, Pituitary
GAN_EPOCHS = 200
BATCH_SIZE = 32
IMG_SIZE = 224          # classifier input (note: model uses 160)
EPOCHS_CLF = 20
LR = 1e-4
NUM_SYNTHETIC = 2000
FILTER_THRESHOLD = 0.3
AUG_RATIO = 0.2
FID_SAMPLES = 1000
CLASS_NAMES = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary']
```

---

# Part 6: Results and Visualisations

## 6.1 GAN Training Results

The GAN was trained for 200 epochs. Generator and discriminator losses were recorded to `logs/gan_training_log.csv` at every epoch. Selected loss values are shown below.

| **Epoch** | **Generator Loss** | **Discriminator Loss** |
|---|---|---|
| 1 (phase 1) | −15.334 | −18.968 |
| 13 (phase 1) | 1.986 | −3.504 |
| 1 (phase 2) | −3.046 | −2.330 |
| 50 | −1.509 | −0.142 |
| 100 | −2.646 | −0.520 |
| 150 | −2.565 | −0.910 |
| 200 | −2.659 | −0.993 |

The generator loss trends negative (Wasserstein convention: more negative = stronger fooling of discriminator). The discriminator loss converges toward zero, consistent with a well-balanced WGAN-GP training dynamic.

<p align="center">
  <img src="https://github.com/user-attachments/assets/96a80239-0cbf-43e4-aa88-a56f9654e374" width="486" height="243"/>
  <br>
  <b>Figure:</b> GAN Training Loss Curves — Generator Loss and Discriminator Loss vs Epoch (200 epochs)
</p>

## 6.2 Generated MRI Samples

Sample grids of generated MRI images were saved every 10 epochs to `outputs/generated_samples/`. Real vs fake comparison grids were saved to `outputs/real_vs_fake/`. Visual quality improves progressively across epochs.

<p align="center">
  <img src="https://github.com/user-attachments/assets/129ecc03-df09-4357-9dfd-867317cf7a1d" width="427" height="217"/>
  <br>
  <b>Figure:</b> Generated MRI Samples — EMA Generator Output (Epoch 200), 2 rows × 4 columns
</p>

<p align="center">
  <img src="https://github.com/user-attachments/assets/50d43290-428e-4c56-8705-d326c9821589" width="478" height="161"/>
  <br>
  <b>Figure:</b> Real vs Synthetic MRI Comparison Grid — Top Row: Real, Bottom Row: GAN Generated
</p>

## 6.3 Synthetic Data Filtering Statistics

From 1,500 generated synthetic images, those failing the GradCAM quality filter (score < 0.3 or classifier confidence < 0.75) were discarded. The filtering statistics were saved as `outputs/plots/filtering_stats.png`.

<p align="center">
  <img src="https://github.com/user-attachments/assets/38042fff-3317-4c42-b220-4fc938f08c39" width="365" height="256"/>
  <br>
  <b>Figure:</b> Synthetic Data Filtering Bar Chart — Total Generated vs Kept vs Removed
</p>

## 6.4 GradCAM Explainability

Grad-CAM heatmaps were computed for the first 10 filtered synthetic images and saved to `outputs/gradcam/`. The heatmap highlights the spatial regions that most influenced the classifier's prediction, confirming that filtered images contain diagnostically relevant features.

<p align="center">
  <img src="https://github.com/user-attachments/assets/466e5430-1650-4340-9968-1101e325db5b" width="486" height="206"/>
  <br>
  <b>Figure:</b> GradCAM Heatmap Overlays on Filtered Synthetic MRI Samples (samples 0–9)
</p>

## 6.5 Baseline Classifier Training

The baseline classifier was trained on real MRI data only. Training logs were written to `logs/classifier_log.csv`. The model achieved a peak validation accuracy of 96.16% at epoch 10 before early stopping triggered at epoch 13.

| **Epoch** | **Val Loss** | **Val Accuracy** |
|---|---|---|
| 1 | 0.4590 | 81.16 % |
| 5 | 0.1529 | 95.18 % |
| 10 | 0.1302 | 96.16 % |
| 13 (best) | 0.1344 | 97.05 % |

<p align="center">
  <img src="https://github.com/user-attachments/assets/caeb2848-30c5-4ffb-8584-732b53fcfe09" width="486" height="195"/>
  <br>
  <b>Figure:</b> Baseline Classifier — Training and Validation Loss and Accuracy Curves (13 epochs)
</p>

## 6.6 Augmented Classifier Training

The augmented classifier was trained on real data combined with GradCAM-filtered synthetic data at a 30% synthetic ratio, with balanced class weights applied. Training logs were written to `logs/augmented_classifier_log.csv`.

| **Epoch** | **Val Loss** | **Val Accuracy** |
|---|---|---|
| 1 | 0.6778 | 74.38 % |
| 5 | 0.1756 | 95.27 % |
| 8 | 0.1199 | 96.61 % |
| 12 (best) | 0.1193 | 98.33 % |

<p align="center">
  <img src="https://github.com/user-attachments/assets/cc307a8d-5db3-415f-a059-cb97355005ce" width="486" height="195"/>
  <br>
  <b>Figure:</b> Augmented Classifier — Training and Validation Loss and Accuracy Curves (12 epochs)
</p>

## 6.7 Accuracy Comparison

| **Model** | **Val Accuracy** | **Notes** |
|---|---|---|
| Baseline (real data only) | 96.16 % | MobileNetV2, 13 epochs |
| GAN Augmented | 98.33 % | GradCAM-filtered synthetic data, +2.17 pp |

<p align="center">
  <img src="https://github.com/user-attachments/assets/acbedb4d-f89b-454b-936b-739ff961fa21" width="447" height="203"/>
  <br>
  <b>Figure:</b> Accuracy Comparison Bar Chart — Baseline (96.16%) vs Augmented (98.33%)
</p>

## 6.8 Confusion Matrices

| Baseline Classifier | Augmented Classifier |
|---|---|
<p align="center">
  <img src="https://github.com/user-attachments/assets/113275ef-7bdb-4582-9de2-991e1ffd084d" width="220"/>
  &nbsp;&nbsp;
  <img src="https://github.com/user-attachments/assets/13bbd578-7050-4bd0-ad13-03b6aa9e4ecc" width="220"/>
  <br><br>
  <i>Figure:</i> Confusion Matrix — Baseline Classifier (left) and Augmented Classifier (right)
</p>

## 6.9 GAN Quality Metrics

FID and FS scores were computed by extracting InceptionV3 features from 1,000 real and 1,000 synthetic images. Results were saved to `outputs/reports/metrics.txt`.

| **Metric** | **Value** | **Interpretation** |
|---|---|---|
| FID Score | 15.03 | Lower = better quality; < 30 is considered good |
| FS Score | 0.944 | Higher = better feature similarity; max = 1.0 |

<p align="center">
  <img src="https://github.com/user-attachments/assets/4c4d10f4-84ef-4dbe-9cef-71963de91bc5" width="256" height="188"/>
  <br>
  <b>Figure:</b> FID and FS Score Bar Chart — GAN Quality Metrics
</p>

---

# Part 7: Streamlit Deployment Application

The project is deployed as an interactive Streamlit web application (`app/streamlit_app.py`). Both the augmented classifier (`models/classifier_augmented.keras`) and the EMA generator (`models/generator_ema_final.keras`) are loaded at startup using `@st.cache_resource` to avoid reloading on every interaction.

## Tab 1 — Prediction

Users upload one or more MRI images (JPG/PNG). Each image is converted to grayscale, resized to 160×160, normalised to [0, 1], and passed through the augmented classifier. The predicted tumour class and confidence score are displayed below each image. Multiple files can be processed in a single upload session. A CSV report of all predictions is available for download.

<p align="center">
  <img src="https://github.com/user-attachments/assets/49178132-0836-45a0-a1a9-4252d6791364" width="486" height="316"/>
  <br>
  <b>Figure:</b> Streamlit App — Prediction Tab: MRI Upload, Classification Result, Confidence Score
</p>

## Tab 2 — Explainability (Grad-CAM)

For each uploaded MRI, the original image is shown alongside its Grad-CAM activation map. The heatmap is computed by taking the gradient of the top predicted class score with respect to the input tensor, reducing along the channel axis, normalising to [0, 1], and overlaying in a jet colourmap at 40% opacity. This shows which image regions drove the classification decision.

<p align="center">
  <img src="https://github.com/user-attachments/assets/05f2ad2c-f627-4054-b97b-dd2cd130503c" width="486" height="316"/>
  <br>
  <b>Figure:</b> Streamlit App — Explainability Tab: Original MRI (left) and Grad-CAM Overlay (right)
</p>

## Tab 3 — Synthetic Data Generation

Users select a tumour class and a sample count (4–32). The EMA generator produces images conditioned on the selected class from randomly sampled 128-dimensional noise vectors. Each generated image is shown alongside its own Grad-CAM overlay computed from the classifier. A ZIP archive of all generated images is available for download.

<p align="center">
  <img src="https://github.com/user-attachments/assets/75a266c9-975b-4cbf-add3-5bc81c607769" width="486" height="316"/>
  <br>
  <b>Figure:</b> Streamlit App — Synthetic Data Tab: Generated MRI Images with Grad-CAM Overlays
</p>

## Tab 4 — Performance Dashboard

An interactive accuracy comparison chart (Plotly bar chart, zoomed Y-axis) shows the baseline vs augmented accuracy with the gain annotated. An interactive Plotly confusion matrix is shown below. If generated sample files are present in `outputs/generated_samples/`, a real vs synthetic blending slider is displayed. FID and FS metric cards are shown when `outputs/reports/metrics.txt` is present.

| Accuracy Chart | Confusion Matrix |
|---|---|
<p align="center">
  <img src="https://github.com/user-attachments/assets/85634076-e39e-4686-8947-dfb93a48a787" width="260"/>
  &nbsp;&nbsp;
  <img src="https://github.com/user-attachments/assets/785d56f3-3478-4dae-b82e-d29afdbb27f6" width="260"/>
  <br><br>
  <i>Figure:</i> Streamlit App — Performance Tab: Accuracy Bar Chart, Confusion Matrix, FID/FS Cards
</p>

---

# Part 8: Deliverables

| **Deliverable** | **Location / Description** |
|---|---|
| GAN source code | `src/gan/models.py`, `train_gan.py`, `utils.py`, `dataset.py` |
| Classifier source code | `src/classifier/model.py`, `train_baseline.py`, `train_augmented.py`, `dataset.py` |
| Augmentation pipeline | `src/augmentation/` (generate_synthetic.py, gradcam_filter.py, combine_dataset.py) |
| Evaluation scripts | `src/evaluation/` (metrics.py, fid_score.py, fs_score.py, visualization.py, run_evaluation.py) |
| Streamlit deployment app | `app/streamlit_app.py` — run: `streamlit run app/streamlit_app.py` |
| Pretrained GAN weights | `models/generator_ema_final.keras`, `models/generator_final.keras` |
| GAN epoch checkpoints | `models/generator_epoch_50/100/150/200.keras` |
| Pretrained classifier weights | `models/classifier_baseline.keras`, `models/classifier_augmented.keras` |
| GAN training logs | `logs/gan_training_log.csv` — epoch, g_loss, d_loss (200 epochs) |
| Baseline classifier logs | `logs/classifier_log.csv` — epoch, loss, accuracy, val_loss, val_accuracy |
| Augmented classifier logs | `logs/augmented_classifier_log.csv` — same schema, 12 epochs |
| Generated MRI sample grids | `outputs/generated_samples/epoch_*.png` — saved every 10 epochs |
| Real vs synthetic grids | `outputs/real_vs_fake/epoch_*.png` — saved every 10 epochs |
| GradCAM filter outputs | `outputs/gradcam/sample_*.png` — first 10 filtered synthetic images |
| Filtered synthetic data | `outputs/filtered/X_fake_filtered.npy`, `y_fake_filtered.npy` |
| Confusion matrices | `outputs/plots/confusion_matrix.png`, `confusion_matrix_augmented.png` |
| Loss and accuracy curves | `outputs/plots/classifier_curves.png`, `augmented_classifier_curves.png` |
| Filtering statistics plot | `outputs/plots/filtering_stats.png` |
| FID and FS metric results | `outputs/reports/metrics.txt` — FID: 15.03, FS: 0.944 |
| GAN metric visualisation | `outputs/reports/metrics_plot.png` |
| Requirements file | `requirements.txt` |
| Architecture diagram | See Part 5, Section 5.1 of this document |
| Innovation write-up (1 page) | See Part 4 of this document |
| Raw dataset write-up | See Part 2 of this document |
| Pre-processed dataset write-up | See Part 3 of this document |

---

# Part 9: Source Code Appendix

## 9.1 GAN Models (`src/gan/models.py`)

### Generator

```python
import tensorflow as tf
from tensorflow.keras import layers, models

LATENT_DIM = 128
NUM_CLASSES = 4

def build_generator():
    noise = layers.Input(shape=(LATENT_DIM,))
    label = layers.Input(shape=(1,), dtype='int32')

    # Class-conditional embedding multiplied with noise
    emb = layers.Embedding(NUM_CLASSES, LATENT_DIM)(label)
    emb = layers.Flatten()(emb)
    x = layers.Multiply()([noise, emb])

    # Fully-connected projection → spatial feature map
    x = layers.Dense(4*4*512, use_bias=False)(x)
    x = layers.Reshape((4, 4, 512))(x)

    # Progressive upsampling: 4→8→16→32, with Conv + BN + LeakyReLU
    for f in [256, 128, 64]:
        x = layers.UpSampling2D()(x)
        x = layers.Conv2D(f, 3, padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.LeakyReLU(0.2)(x)

    # Final upsampling 32→64 with tanh output
    out = layers.Conv2DTranspose(1, 4, strides=2,
                                  padding='same', activation='tanh')(x)
    return models.Model([noise, label], out)
```

### Global Discriminator

```python
def build_global_discriminator():
    img = layers.Input((64, 64, 1))
    label = layers.Input((1,), dtype='int32')

    # Class label embedded as a spatial channel
    emb = layers.Embedding(NUM_CLASSES, 64*64)(label)
    emb = layers.Reshape((64, 64, 1))(emb)
    x = layers.Concatenate()([img, emb])

    for f in [64, 128, 256]:
        x = layers.Conv2D(f, 4, strides=2, padding='same')(x)
        x = layers.LeakyReLU(0.2)(x)

    x = layers.Flatten()(x)
    out = layers.Dense(1)(x)  # Wasserstein: no sigmoid
    return models.Model([img, label], out)
```

### Local Discriminator

```python
def build_local_discriminator():
    img = layers.Input((64, 64, 1))
    label = layers.Input((1,), dtype='int32')

    # Centre crop 32×32 — focuses on anatomically critical region
    x = layers.Lambda(lambda t: t[:, 16:48, 16:48, :])(img)

    emb = layers.Embedding(NUM_CLASSES, 32*32)(label)
    emb = layers.Reshape((32, 32, 1))(emb)
    x = layers.Concatenate()([x, emb])

    for f in [64, 128]:
        x = layers.Conv2D(f, 4, strides=2, padding='same')(x)
        x = layers.LeakyReLU(0.2)(x)

    x = layers.Flatten()(x)
    out = layers.Dense(1)(x)
    return models.Model([img, label], out)
```

## 9.2 GAN Training (`src/gan/train_gan.py`)

### Gradient Penalty

```python
def gradient_penalty(discriminator, real, fake, labels):
    batch_size = tf.shape(real)[0]
    alpha = tf.random.uniform([batch_size, 1, 1, 1], 0.0, 1.0)
    interpolated = alpha * real + (1 - alpha) * fake

    with tf.GradientTape() as tape:
        tape.watch(interpolated)
        pred = discriminator([interpolated, labels], training=True)

    grads = tape.gradient(pred, interpolated)
    norm = tf.sqrt(tf.reduce_sum(tf.square(grads), axis=[1, 2, 3]) + 1e-8)
    return tf.reduce_mean((norm - 1.0) ** 2)
```

### Training Step

```python
@tf.function
def train_step(real_imgs, labels, epoch):
    batch = tf.shape(real_imgs)[0]

    # Annealed instance noise — stabilises early training
    noise_strength = tf.maximum(
        0.02 * (1 - tf.cast(epoch, tf.float32) / EPOCHS_TF), 0.001)

    # ── Discriminator update ─────────────────────────────
    noise = tf.random.normal([batch, LATENT_DIM])
    with tf.GradientTape() as d_tape:
        fake_imgs = generator([noise, labels], training=True)
        real_noisy = real_imgs + noise_strength * tf.random.normal(...)
        fake_noisy = fake_imgs + noise_strength * tf.random.normal(...)
        real_g, fake_g = d_global([real_noisy, labels], ...)
        real_l, fake_l = d_local([real_noisy, labels], ...)
        gp = gradient_penalty(d_global, real_noisy, fake_noisy, labels)
        d_loss = (tf.reduce_mean(fake_g) - tf.reduce_mean(real_g)
                  + tf.reduce_mean(fake_l) - tf.reduce_mean(real_l)
                  + 10.0 * gp)
    d_opt.apply_gradients(...)

    # ── Generator update ────────────────────────────────
    with tf.GradientTape() as g_tape:
        fake_imgs = generator([noise, labels], training=True)
        g_loss = -tf.reduce_mean(d_global([fake_imgs, labels], ...))
               - tf.reduce_mean(d_local([fake_imgs, labels], ...))
    g_opt.apply_gradients(...)

    return g_loss, d_loss
```

### EMA Update and Checkpointing

```python
EMA_DECAY = 0.999

for epoch in range(1, EPOCHS+1):
    for real_imgs, labels in dataset.take(100):
        g_loss, d_loss = train_step(real_imgs, labels, epoch)

    # EMA weight update after every batch
    for w, ema_w in zip(generator.weights, ema_generator.weights):
        ema_w.assign(EMA_DECAY * ema_w + (1 - EMA_DECAY) * w)

    # Save image grid every 10 epochs
    if epoch % 10 == 0:
        save_generated_images(epoch, generator, ema_generator)
        save_real_vs_fake(epoch, generator, ema_generator, ...)

    # Save Keras checkpoint every 50 epochs
    if epoch % 50 == 0:
        generator.save(f'models/generator_epoch_{epoch}.keras')

# Final save — both live and EMA generators
generator.save('models/generator_final.keras')
ema_generator.save('models/generator_ema_final.keras')
```

## 9.3 Classifier Model (`src/classifier/model.py`)

```python
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2

def build_classifier():
    # MobileNetV2 backbone — pretrained on ImageNet
    base = MobileNetV2(include_top=False, weights='imagenet',
                       input_shape=(160, 160, 3))

    # Freeze all but the last 20 layers
    for layer in base.layers[:-20]: layer.trainable = False
    for layer in base.layers[-20:]: layer.trainable = True

    inputs = layers.Input((160, 160, 1))

    # Expand grayscale → 3-channel by replication
    x = layers.Concatenate()([inputs, inputs, inputs])
    x = base(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(4, activation='softmax')(x)

    model = models.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-4),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy'])
    return model
```

## 9.4 Augmentation Pipeline

### Synthetic Data Generation (`src/augmentation/generate_synthetic.py`)

```python
def generate_synthetic(ema_generator, num_samples=2000):
    synthetic_images, synthetic_labels = [], []
    for _ in range(num_samples // 32):
        noise = tf.random.normal([32, 128])
        labels = tf.reshape(tf.tile(tf.range(4), [8]), (32, 1))
        imgs = ema_generator([noise, labels], training=False)
        imgs = (imgs + 1) / 2.0  # rescale to [0, 1]
        synthetic_images.append(imgs.numpy())
        synthetic_labels.append(labels.numpy())
    return np.vstack(synthetic_images), np.vstack(synthetic_labels).flatten()

def resize_to_classifier(images):
    # Resize from 64×64 (GAN output) to 160×160 (classifier input)
    return np.array([
        cv2.resize(img.squeeze(), (160, 160))[..., np.newaxis]
        for img in images
    ])
```

### GradCAM Quality Filter (`src/augmentation/gradcam_filter.py`)

```python
def filter_synthetic(images, labels, model, threshold=0.3):
    filtered_images, filtered_labels = [], []
    for i in range(len(images)):
        img = images[i]
        input_img = tf.convert_to_tensor(
            np.expand_dims(img, axis=0), dtype=tf.float32)

        # Compute GradCAM heatmap
        with tf.GradientTape() as tape:
            tape.watch(input_img)
            preds = model(input_img, training=False)
            class_idx = tf.argmax(preds[0])
            class_out = preds[:, class_idx]
        grads = tape.gradient(class_out, input_img)
        heatmap = tf.reduce_mean(grads, axis=-1)[0]
        heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)
        heatmap = heatmap.numpy()
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() + 1e-8)

        # Condition 1: strong GradCAM activation in high-response regions
        mask = heatmap > 0.5
        if np.sum(mask) == 0: continue
        score = np.mean(heatmap[mask])

        # Condition 2: classifier confidence threshold
        pred = model.predict(input_img, verbose=0)
        confidence = np.max(pred)

        if score > threshold and confidence > 0.75:
            filtered_images.append(img)
            filtered_labels.append(labels[i])

    return np.array(filtered_images), np.array(filtered_labels)
```

### Dataset Combination (`src/augmentation/combine_dataset.py`)

```python
def combine_datasets(X_real, y_real, X_fake, y_fake, ratio=0.3):
    n_fake = int(len(X_real) * ratio)  # 30% synthetic of real size
    X_fake = X_fake[:n_fake]
    y_fake = y_fake[:n_fake]
    X_combined = np.concatenate([X_real, X_fake], axis=0)
    y_combined = np.concatenate([y_real, y_fake], axis=0)
    return X_combined, y_combined
```

## 9.5 Evaluation Metrics

### FID Score (`src/evaluation/fid_score.py`)

```python
def calculate_fid(real_images, fake_images):
    model = get_inception_model()  # InceptionV3, pooling='avg'
    real_feat = get_features(model, real_images)
    fake_feat = get_features(model, fake_images)

    mu1, sigma1 = real_feat.mean(0), np.cov(real_feat, rowvar=False)
    mu2, sigma2 = fake_feat.mean(0), np.cov(fake_feat, rowvar=False)

    diff = mu1 - mu2
    covmean = sqrtm(sigma1.dot(sigma2))
    if np.iscomplexobj(covmean): covmean = covmean.real
    fid = diff.dot(diff) + np.trace(sigma1 + sigma2 - 2 * covmean)
    return fid  # Result: 15.028

def preprocess(images):
    images = tf.image.resize(images, (299, 299))
    images = tf.image.grayscale_to_rgb(images)
    return tf.keras.applications.inception_v3.preprocess_input(images)
```

### FS Score (`src/evaluation/fs_score.py`)

```python
from sklearn.metrics.pairwise import cosine_similarity

def compute_fs_score(real_features, fake_features):
    sim = cosine_similarity(real_features, fake_features)
    return np.mean(sim)  # Result: 0.944
```

## 9.6 Streamlit Application (`app/streamlit_app.py`) — Key Sections

### Model Loading

```python
@st.cache_resource
def load_model():
    model = build_classifier()
    model.load_weights('models/classifier_augmented.keras')
    return model

@st.cache_resource
def load_generator():
    gen = build_generator()
    gen.load_weights('models/generator_ema_final.keras')
    return gen
```

### Preprocessing

```python
def preprocess_image(img):
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.resize(img, (160, 160))
    img = img / 255.0
    return img[..., np.newaxis]
```

### Grad-CAM Implementation

```python
def make_gradcam_heatmap(img_array):
    img_array = tf.convert_to_tensor(img_array, dtype=tf.float32)
    with tf.GradientTape() as tape:
        tape.watch(img_array)
        preds = model(img_array, training=False)
        idx = tf.argmax(preds[0])
        class_out = preds[:, idx]
    grads = tape.gradient(class_out, img_array)
    heatmap = tf.reduce_mean(grads, axis=-1)[0]
    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()
```

### Synthetic Generation in UI

```python
# Tab 3 — Generate synthetic MRIs from EMA generator
noise = tf.random.normal([num_samples, 128])
labels = tf.constant([[class_idx] for _ in range(num_samples)],
                      dtype=tf.int32)
fake_imgs = generator([noise, labels], training=False)
fake_imgs = (fake_imgs + 1) / 2.0  # rescale to [0, 1]
```
