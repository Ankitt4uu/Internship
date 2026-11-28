# MedImg-AI: 10-Minute Final Presentation Guide

> **Submission Deliverable**: Complete 10-minute presentation guide covering **Problem**, **Design**, **Challenges**, **Results**, and **Next Steps**, along with a live demo script and executive Q&A preparation.

---

## 1. Timing & Structure (10-Minute Presentation)

```
[00:00 - 02:00]  1. The Problem: The AI Trust Deficit in Radiology
[02:00 - 04:00]  2. System Design & The "Trust Layer" Architecture
[04:00 - 06:30]  3. Interactive Live Demo
[06:30 - 08:00]  4. Engineering & Scientific Challenges Overcome
[08:00 - 09:15]  5. Quantitative Results & Evaluation
[09:15 - 10:00]  6. Next Steps, Strategic Roadmap & Q&A
```

---

## 2. Slide-by-Slide Deck Outline & Speaking Script

### Part 1: The Problem (2 Minutes)
* **Slide 1: Title Slide**:
  * *Title*: MedImg-AI: A Trustworthy, Explainable Decision-Support Platform for Medical Imaging.
  * *Speaker Script*:
    > "Radiologists face escalating scan volumes, cognitive fatigue, and high diagnostic burnout. While AI has achieved high accuracy on paper, less than 5% of commercial models achieve trusted clinical adoption. Why? Because deep neural networks are black boxes. They are dangerously overconfident on errors, they don't explain where they are looking, and they provide zero legal or cryptographic audit trails."
* **Slide 2: The Core Problem: The "Black Box Dilemma"**:
  * *Key Visual*: Side-by-side comparison of opaque AI vs. MedImg-AI's multi-layered trust verification.
  * *Key Pain Points*:
    1. **Misleading Overconfidence**: Softmax models report 95%+ confidence on ambiguous or corrupted images.
    2. **Shortcut Learning**: Models frequently key off hospital text, surgical hardware, or markers rather than pathology.
    3. **No Tamper Protection**: Regulatory mandates (FDA, HIPAA) require immutable records of human-AI interaction.

---

### Part 2: System Design & Architecture (2 Minutes)
* **Slide 3: End-to-End System Architecture**:
  * *Key Visual*: System Architecture Diagram (`docs/ARCHITECTURE.md`).
  * *Components*:
    1. **PACS / DICOM Native (Orthanc)**: Seamless hospital integration via standard DICOM C-STORE and REST APIs.
    2. **FastAPI AI Orchestrator**: Sub-300ms synchronous inference dispatch with SQLite persistence.
    3. **React 18 PACS Viewer**: Dark-mode workstation with prioritized worklists and real-time Grad-CAM blending.
* **Slide 4: The 5 Pillars of the "Trust Layer"**:
  1. **Visual Attribution (Grad-CAM)**: Heatmap overlay verifying attention on actual anatomical margins.
  2. **Probability Calibration (Temperature Scaling)**: L-BFGS scaling ($T=1.15$) aligning confidence with empirical reality.
  3. **Epistemic Uncertainty (Monte Carlo Dropout)**: $N=10$ stochastic passes ($\pm \sigma$) triaging difficult cases.
  4. **Out-of-Distribution Gating**: Free-energy scoring (cutoff $-1.666$) filtering out non-chest scans.
  5. **Cryptographic SHA-256 Ledger**: Immutable hash chain ($H_i = \text{SHA256}(H_{i-1} \parallel \text{data})$) sealing all decisions.

---

### Part 3: Live System Demonstration (2.5 Minutes)
*(Refer to [`docs/DEMO_GUIDE.md`](DEMO_GUIDE.md) for the click-by-click walkthrough)*
* **Step 1: Instant Ingestion**: Click **`➕ New Demo Study`**; show < 300 ms inference and immediate worklist display.
* **Step 2: Worklist Triage**: Highlight that high-uncertainty and OOD cases automatically surface to the top of the queue.
* **Step 3: Grad-CAM Blending**: Smoothly drag the **Heatmap opacity slider** (0% to 100%) over the cardiac silhouette.
* **Step 4: Calibrated Probabilities & Error Bars**: Demonstrate calibrated findings with standard deviation bounds (e.g. `± 1.8%`).
* **Step 5: Clinical Decision**: Click **Approve** (and show that **Reject** strictly mandates an explanatory rationale).
* **Step 6: Cryptographic Proof**: Open **Audit log** -> Click **Verify hash chain** -> Show **`Chain intact ✓`**.

---

### Part 4: Key Engineering & Scientific Challenges (1.5 Minutes)
* **Slide 5: Technical Hurdles Overcome**:
  1. **Patient-Level Data Leakage**: Standard random splits leak multiple images of the same patient between train and test sets, artificially inflating test accuracy. We enforced strict `GroupShuffleSplit` on `patient_id`.
  2. **Asymmetric Data Augmentation**: Standard computer vision uses random horizontal flips. In thoracic radiology, horizontal flips invert cardiac anatomy (situs inversus / dextrocardia). We strictly disabled horizontal flips.
  3. **Temperature Scaling Overfitting**: Unconstrained L-BFGS on small validation sets overfit and exploded temperature to $T=588$, collapsing all probabilities to a flat 50.0%. We clamped $T \in [0.5, 3.0]$ and achieved optimal $T=1.15$.
  4. **PACS Deduplication**: Orthanc keys studies by `StudyInstanceUID` and silently ignores re-uploaded files. We engineered automated unique UID generation for seamless demo studies.

---

### Part 5: Quantitative Results & Evaluation (1.25 Minutes)
* **Slide 6: Performance & Calibration**:
  * *Classification AUROC*: Strong anatomical separation (Cardiomegaly AUROC = **0.714**).
  * *Calibration ECE*: Expected Calibration Error reduced from **0.2883 to 0.2556** (a **3.27%** absolute improvement).
  * *Volumetric 3D Segmentation*: MONAI 3D U-Net evaluated on MSD Task09 Spleen abdominal CT scans.
* **Slide 7: Demographic Fairness & Algorithmic Bias Audit**:
  * Disclosed transparently in our Model Card (`docs/MODEL_CARD.md`):
    - Male vs. Female AUROC disparities (e.g. breast tissue attenuation masking basilar blunting in pleural effusion).
    - Portable AP vs. Upright PA disparities (supine positioning magnifying cardiac shadow).
  * *Key Takeaway*: These disparities prove why autonomous AI is unacceptable and human-in-the-loop review is mandatory.

---

### Part 6: Next Steps, Strategic Roadmap & Q&A (0.75 Minutes)
* **Slide 8: Future Directions**:
  1. **Multi-Center External Validation**: Validate across diverse scanner vendors (Siemens, GE, Philips) on MIMIC-CXR and NIH datasets.
  2. **DICOMweb Standards**: Upgrade to standard WADO-RS and QIDO-RS protocols for plug-and-play hospital PACS integration.
  3. **Conformal Prediction**: Implement mathematically guaranteed coverage bounds at a 95% confidence interval.
  4. **Regulatory SaMD Roadmap**: Initiate documentation compliant with FDA 510(k) and EU MDR Class IIa guidelines.

---

## 3. Anticipated Evaluator Questions & Winning Responses

| Anticipated Evaluator Question | Recommended Executive Response |
|---|---|
| **"Why not just show raw model probabilities?"** | *"Modern deep networks are known to be severely uncalibrated due to batch normalization and depth. An uncalibrated model might say 99% confident on a noisy image. Temperature scaling brings model confidence into direct alignment with empirical accuracy, which is vital for clinician trust."* |
| **"Why use an append-only hash chain instead of standard database logging?"** | *"Standard database logs can be easily backdated or altered by anyone with DB admin privileges. With SHA-256 hash chaining, every entry cryptographically locks the previous record. Any modification immediately invalidates every subsequent block, providing verifiable proof for legal and regulatory compliance."* |
| **"How does this handle non-chest images uploaded by mistake?"** | *"Our Out-of-Distribution guard computes the free-energy score across output logits. If the score exceeds our 99th-percentile cutoff (-1.666), the system automatically flags the scan as OOD and warns the clinician before misleading diagnosis occurs."* |
