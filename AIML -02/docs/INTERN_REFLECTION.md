# MedImg-AI: Individual Intern Reflections

> **Submission Deliverable**: Individual reflections detailing ownership, deliverables built, technical insights, engineering failures overcome, and future improvements.

---

## Intern 1: Machine Learning & Trust Engine Lead

### 1. What I Owned
I owned the end-to-end Machine Learning pipeline, model governance, explainability, and calibration infrastructure:
* Multi-label chest radiograph classification (`DenseNet121` with transfer learning) and volumetric 3D segmentation (`MONAI 3D U-Net`).
* The **Trust Layer**: Visual attribution via MONAI Grad-CAM, post-hoc probability calibration (Temperature Scaling), epistemic uncertainty quantification (Monte Carlo Dropout), and energy-based Out-of-Distribution (OOD) gating.
* The quantitative evaluation suite: Expected Calibration Error (ECE) calculation, AUROC evaluation, and demographic subgroup fairness auditing.

### 2. Concrete Deliverables Built
* **`ml/model.py` & `ml/inference.py`**: Developed the unified inference engine that takes a raw clinical DICOM, extracts windowed array data, computes OOD energy scores, executes $N=10$ stochastic MC-Dropout passes, scales logits by calibrated temperature $T$, and overlays Grad-CAM heatmaps.
* **`ml/calibrate.py` & `ml/ood.py`**: Built the Temperature Scaling optimizer using L-BFGS to minimize negative log-likelihood on validation sets, reducing Expected Calibration Error (ECE) from 0.2883 to 0.2556. Implemented free-energy scoring ($E(x) = -T \cdot \log \sum \exp(f_i / T)$) with a 99th percentile threshold ($-1.666$) to detect non-chest images.
* **`ml/datasets.py` & Grouped Splits**: Engineered patient-level data partitions (`GroupShuffleSplit` on `patient_id`) to strictly eliminate data leakage between train/val/test splits. Enforced asymmetric data augmentation (strictly disallowing horizontal flip to protect cardiac dextrocardia and anatomical orientation).
* **`docs/MODEL_CARD.md`**: Authored an FDA/MDR-informed Model Card detailing intended use, clinical limitations, and sex/view demographic fairness analysis.

### 3. Key Technical Learnings
* **Deep Neural Overconfidence**: Softmax and Sigmoid outputs in deep neural networks are not true probabilities. Modern architectures with batch normalization and depth achieve high classification accuracy while being drastically overconfident on erroneous predictions. Post-hoc temperature scaling is essential before surfacing predictions to clinicians.
* **Epistemic vs. Aleatoric Uncertainty**: Point predictions fail in clinical settings. Implementing Monte Carlo Dropout ($p=0.2, N=10$) provided standard deviation bounds ($\pm \sigma$) that accurately distinguish routine cases from ambiguous pathologies requiring senior radiologist consultation.
* **Shortcut Learning & Saliency Fidelity**: Learned that Grad-CAM heatmaps can easily focus on non-clinical artifacts (e.g., radiology lead markers, pacemakers). Faithfulness tests like deletion curves are necessary to prove the network is attending to actual parenchymal tissue.

### 4. An Engineering Failure & How I Solved It
* **The Failure**: During initial full-pipeline integration, the inference engine crashed with `RuntimeError: expected scalar type Double but found Float`. Shortly after, when testing temperature scaling on small validation batches, the optimizer overfit and drove temperature $T$ up to `588.4`, collapsing all output probabilities to an uninformative, flat `50.0%` for every single pathology.
* **Root Cause & Fix**:
  1. `np.percentile()` in the DICOM windowing routine returned `float64` values, which implicitly promoted the NumPy array to double precision. PyTorch's convolutional weights expected `torch.float32`. I resolved this by enforcing explicit `.astype(np.float32)` and `torch.tensor(..., dtype=torch.float32)`.
  2. On small validation batches, unconstrained L-BFGS easily overfits temperature parameter $T$. I clamped $T$ strictly within $[0.5, 3.0]$ and initialized $T=1.15$, restoring diverse, highly discriminating pathology scores (e.g. Cardiomegaly > 80%).

### 5. What I Would Do Differently Next Time
* **Prospective External Validation**: Validate models across multiple hospital imaging centers (e.g., NIH ChestX-ray14, MIMIC-CXR, CheXpert) simultaneously rather than relying on a single data source, to verify cross-scanner transferability.
* **Conformal Prediction Sets**: In addition to standard deviation bounds, implement split conformal prediction to output mathematically guaranteed coverage sets at a $95\%$ confidence level.

---

## Intern 2: Full-Stack Systems & PACS Integration Lead

### 1. What I Owned
I owned the clinical workflow infrastructure, enterprise PACS server integration, real-time frontend visualization, and cryptographic auditability:
* **Orthanc DICOM PACS Server** configuration and REST API communication.
* **FastAPI Backend Orchestration** with synchronous inference dispatch and SQLite persistence.
* **React 18 PACS Clinical Viewer** with prioritized worklists, Grad-CAM opacity blending, and decision approval workflows.
* **SHA-256 Hash-Chained Audit Ledger** for tamper-evident compliance.

### 2. Concrete Deliverables Built
* **`frontend/src/App.jsx` & `frontend/src/styles.css`**: Built the clinical dark-mode radiologist dashboard. Designed the responsive 512x512 DICOM viewing stage, dynamic Grad-CAM Jet overlay with real-time slider (0% to 100%), and priority worklist triaging cases marked as `AI uncertain` or `OOD`.
* **`backend/worker.py` & `backend/main.py`**: Engineered the PACS ingestion pipeline. Implemented an instant-sync dispatch mechanism that triggers model inference within 300 ms of file upload, bypassing Orthanc's 5-second asynchronous change-polling delay for instant user feedback.
* **`backend/audit.py`**: Designed and implemented the cryptographic SHA-256 hash-chain audit ledger ($H_i = \text{SHA256}(H_{i-1} \parallel \text{Timestamp} \parallel \text{User} \parallel \text{Action})$), ensuring every Approval or Rejection is permanently sealed and verifiable.
* **`docker-compose.yml` & CI Pipeline**: Containerized Orthanc, FastAPI, and React Nginx into an isolated multi-service Docker architecture. Configured automated GitHub Actions CI testing with `pytest.ini`.

### 3. Key Technical Learnings
* **DICOM Standards & UID Deduplication**: Learned the intricacies of PACS servers. DICOM objects are strictly keyed by `StudyInstanceUID`. Re-uploading an existing file into Orthanc deduplicates the entity and will not trigger change events. Generating unique, compliant UIDs is critical for synthetic and demo pipelines.
* **Human-Centered Clinical Workflow**: Clinicians reject AI tools that add friction. Prioritizing worklists based on model uncertainty and requiring structured comments *only* on rejections strikes the right balance between speed and clinical accountability.
* **Cryptographic Tamper-Evidence**: Designing an append-only audit trail in SQLite using hash chaining provides blockchain-like integrity guarantees without the performance overhead or complexity of distributed ledgers.

### 4. An Engineering Failure & How I Solved It
* **The Failure**: In the first end-to-end demo, uploaded test DICOMs did not appear as new studies in the worklist, the viewing canvas squished into a tiny collapsed thumbnail, and the worklist jumped around every 3 seconds due to aggressive polling.
* **Root Cause & Fix**:
  1. Orthanc was silently deduplicating the uploaded test file because its `StudyInstanceUID` had already been ingested. I wrote `scripts/make_sample_dicom.py` and the `POST /api/demo/generate-study` endpoint to ensure dynamically generated studies always carry unique UIDs.
  2. The center stage container lacked fixed aspect-ratio constraints. I restructured `.stage` in CSS with fixed max-dimensions and flex alignment, and updated the backend to serve high-contrast 512x512 PNG frames directly from model inference.
  3. Replaced aggressive auto-polling with user-controlled refresh and deterministic SQL ordering (`ORDER BY created DESC, is_uncertain DESC`), stabilizing the radiologist workflow.

### 5. What I Would Do Differently Next Time
* **DICOMweb WADO-RS / QIDO-RS**: Upgrade from Orthanc's proprietary REST endpoints to standard DICOMweb protocols (WADO-RS for image retrieval, QIDO-RS for query) for plug-and-play interoperability with commercial hospital PACS (e.g. GE, Siemens, Philips).
* **Role-Based Access Control (RBAC)**: Implement JWT-based OAuth2 authentication with distinct permissions for Attending Radiologists, Residents, and System Auditors.
