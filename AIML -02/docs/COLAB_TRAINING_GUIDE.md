# Google Colab Training & Trust Pipeline Guide
**Project:** MedImg-AI — Trustworthy AI-Assisted Medical Imaging Review  
> **DISCLAIMER:** *FOR EDUCATION AND RESEARCH ONLY. NOT FOR CLINICAL USE.*

---

## 1. Overview
The training pipeline for MedImg-AI is optimized for execution on **Google Colab** (with free or pro T4/V100/A100 GPUs). Once trained, the generated weights and calibration artifacts are exported and placed directly into your local `models/` directory for local inference, Orthanc integration, and radiologist review.

A turnkey Jupyter Notebook is provided in this repository at:
`notebooks/medimg_ai_colab_training.ipynb`

---

## 2. Step-by-Step Google Colab Workflow

### Step 1: Open Notebook in Google Colab
1. Open your browser and navigate to [Google Colab](https://colab.research.google.com).
2. Click **Upload** and upload `notebooks/medimg_ai_colab_training.ipynb` from your local machine (`d:/medimg-ai/notebooks/medimg_ai_colab_training.ipynb`).
3. Set your runtime to GPU:
   - Click **Runtime** > **Change runtime type**.
   - Under *Hardware accelerator*, select **T4 GPU** (or any available GPU).
   - Click **Save**.

---

### Step 2: Choose Your Public Dataset
The project supports public benchmark datasets:

| Dataset | Modality | Task | Access | Recommended For |
|---|---|---|---|---|
| **CheXpert-v1.0-small** | Chest X-ray (CR/DX) | Multi-label classification (5 pathologies) | Stanford ML Group (Free registration) | Primary Classification |
| **NIH ChestX-ray14** | Chest X-ray (CR/DX) | Multi-label classification (14 pathologies) | NIH Clinical Center / Kaggle | Alternative Classification |
| **RSNA Pneumonia** | Chest X-ray (DICOM) | Binary / Bounding Box | Kaggle (RSNA) | DICOM format exploration |
| **MSD Task09_Spleen** | 3D Abdominal CT | 3D Organ Segmentation | Medical Decathlon (Auto-download via MONAI) | 3D U-Net Segmentation |
| **Synthetic Demo Dataset** | Chest X-ray PNG | Fast pipeline verification | Built into notebook (`prepare_dataset.py`) | Instant testing (1-2 mins) |

#### How to load data in Colab:
- **Fast / Demonstration Mode**: Set `DATASET_MODE = "synthetic"` in Cell 4. The notebook automatically generates anatomically structured synthetic chest radiographs and labels in 5 seconds.
- **CheXpert-v1.0-small**:
  1. Mount Google Drive:
     ```python
     from google.colab import drive
     drive.mount('/content/drive')
     ```
  2. Copy or unzip your CheXpert archive into `data/raw/`.
  3. Format the labels:
     ```bash
     !python scripts/prepare_dataset.py --source chexpert --input-csv data/raw/CheXpert-v1.0-small/train.csv
     ```
- **NIH ChestX-ray14**:
  Use Kaggle CLI in Colab:
  ```bash
  !pip install -q kaggle
  # Upload your kaggle.json to ~/.kaggle/
  !kaggle datasets download -d nih-chest-xrays/data
  !unzip -q data.zip -d data/raw/nih
  !python scripts/prepare_dataset.py --source nih --input-csv data/raw/nih/Data_Entry_2017.csv
  ```

---

### Step 3: Medical Preprocessing & Transforms (MONAI)
In Cell 5, MONAI transforms handle:
- **Loading & Channel Formatting**: `LoadImage`, `EnsureChannelFirst(channel_dim="no_channel")`.
- **Spatial Resizing**: Resized to 224x224 for classification or 96x96x96 sliding windows for 3D CT.
- **Intensity Normalization**: `ScaleIntensity` (maps pixel intensities to [0, 1]).
- **Data Augmentation**: `RandRotate`, `RandZoom`, `RandAdjustContrast`.
- **Anatomical Constraint**: **NO horizontal flip!** Human cardiac anatomy is asymmetric (heart on the left). Flipping radiographs horizontally introduces situs inversus, producing anatomically invalid samples.
- **Patient-Level Splitting (70/15/15)**: `GroupShuffleSplit` on `patient_id` ensures images of the same patient never leak between train, validation, and test splits.

---

### Step 4: Model Training (DenseNet121 / EfficientNet)
In Cell 6:
- Architecture: `DenseNet121` (or `EfficientNetBN`) with ImageNet transfer learning.
- Loss function: `BCEWithLogitsLoss` with positive class re-weighting:
  $$\text{pos\_weight} = \frac{N - N_{\text{pos}}}{N_{\text{pos}}}$$
  This counters severe pathology imbalance.
- Regularization: Dropout $p=0.2$ for **Monte Carlo Dropout** uncertainty estimation during inference.
- Learning rate scheduler: `CosineAnnealingLR`.
- Validation: Evaluates multi-label AUROC per pathology after every epoch and saves best checkpoint to `models/cls.pt` and validation logits to `models/val_logits.npz`.

---

### Step 5: Trust Layer — Temperature Scaling Calibration & ECE
In Cell 7:
Deep networks are known to be overconfident on out-of-training distributions or difficult cases.
- We fit a single scalar temperature $T > 0$ using L-BFGS optimization on the validation set logits:
  $$\min_T \mathcal{L}_{\text{BCE}}\left(\frac{\mathbf{z}}{T}, \mathbf{y}\right)$$
- Expected Calibration Error (ECE) is computed before and after calibration:
  $$\text{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{N} |\text{acc}(B_m) - \text{conf}(B_m)|$$
- Outputs:
  - `models/calibration.json`: Saved temperature $T$ and 99th-percentile energy threshold for OOD rejection.
  - `docs/reliability_diagram.png`: Reliability curve comparing uncalibrated vs calibrated confidence.

---

### Step 6: Subgroup Performance Evaluation & Bias Audit
In Cell 8:
Medical AI requires reporting demographic fairness:
- Calculates AUROC across the overall test set.
- Calculates stratified AUROC by **Patient Sex** (`M` vs `F`) and **Radiographic View** (`PA` vs `AP`).
- Saves findings to `models/eval_metrics.json`.

---

### Step 7: Explainability (Grad-CAM & Deletion Curve Faithfulness)
In Cell 9:
- Uses MONAI's `GradCAM` hooked into the final feature maps (`class_layers.relu` for DenseNet).
- Computes normalized saliency heatmaps for the top predicted condition.
- **Deletion Curve Faithfulness Check**: Iteratively zeroes out the highest-saliency pixels and records the drop in model probability. If the explanation is faithful, probability drops sharply as top salient pixels are ablated.

---

### Step 8: 3D Volumetric Segmentation (MONAI 3D U-Net)
In Cell 10:
- Uses MONAI's `DecathlonDataset` which automatically downloads Task09_Spleen 3D abdominal CT scans.
- Trains 3D `UNet` with `DiceCELoss`.
- Evaluates Mean Dice score using `sliding_window_inference(spatial_size=(96, 96, 96))`.
- Saves weights to `models/seg.pt`.

---

### Step 9: Export Artifacts to Local Machine
In Cell 11:
- Packages all trained weights and metadata:
  ```bash
  zip -r models_export.zip models/ docs/reliability_diagram.png
  ```
- Calls `google.colab.files.download("models_export.zip")`.
- Unzip `models_export.zip` on your local PC and place the contents inside:
  `d:\medimg-ai\models\`

The directory `models/` on your PC will contain:
- `cls.pt` (Trained classification weights)
- `calibration.json` (Temperature parameter + OOD energy threshold)
- `eval_metrics.json` (Per-pathology and subgroup AUROC)
- `seg.pt` (3D U-Net segmentation weights)
- `val_logits.npz` (Validation logits)

---

## 3. Running the Full Local Platform with Docker

Once your models are in `d:\medimg-ai\models\`:

1. **Launch the platform**:
   ```bash
   docker compose up --build
   ```
2. **Access the user interfaces**:
   - **React Radiologist Viewer**: [http://localhost:3000](http://localhost:3000)
   - **Orthanc DICOM Server**: [http://localhost:8042](http://localhost:8042) (User: `orthanc`, Pass: `orthanc`)
   - **FastAPI Documentation**: [http://localhost:8000/docs](http://localhost:8000/docs)
3. **Upload a study**:
   - Click **Choose File** in the React viewer and upload `synthetic.dcm` (or any chest X-ray DICOM).
   - The worker automatically triggers inference, computes calibrated probabilities, applies Monte Carlo uncertainty, generates the Grad-CAM heatmap overlay, and displays the case in the radiologist worklist!
