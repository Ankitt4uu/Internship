# MedImg-AI System Architecture & Engineering Blueprint

> **Notice**: For Education and Research Demonstration Only.

---

## 1. System Overview

MedImg-AI bridges the gap between deep learning research and clinical PACS workflows. The system is designed around a **Human-in-the-Loop Trust Architecture**, ensuring that no automated decision is made without clinical oversight, calibrated confidence, visual explainability, and cryptographic auditability.

```mermaid
flowchart TD
    subgraph DICOM_Ingestion["1. Clinical DICOM Ingestion"]
        Upload["Client Web Upload (DICOM)"]
        PACS["Orthanc DICOM Server (PACS)\nPorts: 8042 (HTTP) / 4242 (DICOM)"]
        Upload -->|POST /api/upload| PACS
    end

    subgraph Backend_Processing["2. AI Backend & Worker"]
        FastAPI["FastAPI Orchestrator\nPort: 8000"]
        SyncWorker["Instant Sync Worker\n(Direct Inference Pipeline)"]
        PACS -->|Instance Data| FastAPI
        FastAPI --> SyncWorker
    end

    subgraph Trust_Engine["3. AI Trust & Inference Engine"]
        Preproc["DICOM Preprocessor\n(Windowing & 512x512 Rescaling)"]
        OOD["Energy-Based OOD Guard\n(Free-Energy Filter)"]
        Model["DenseNet121 Multi-Label Model\n(ImageNet Transfer)"]
        MCDropout["Monte Carlo Dropout\n(N=10 Epistemic Uncertainty)"]
        Calib["Temperature Scaling\n(ECE Clamped T in [0.5, 3.0])"]
        GradCAM["MONAI Grad-CAM Generator\n(Class Attribution Saliency)"]

        SyncWorker --> Preproc
        Preproc --> OOD
        OOD --> Model
        Model --> MCDropout
        MCDropout --> Calib
        Calib --> GradCAM
    end

    subgraph Persistence["4. Storage & Audit"]
        DB[("SQLite Database\n(studies table)")]
        Ledger[("SHA-256 Hash Chain\n(audit_log table)")]
        SyncWorker -->|Inference Results| DB
        FastAPI -->|Human Approvals/Rejections| Ledger
    end

    subgraph Frontend_Viewer["5. Radiologist Review Interface"]
        ReactUI["React 18 PACS Viewer\nPort: 3000"]
        Worklist["Worklist (Prioritized Triage)"]
        Stage["512x512 DICOM + Grad-CAM Stage"]
        Review["Approve / Reject Action Panel"]
        AuditTab["Tamper-Evident Ledger Inspector"]

        ReactUI --> Worklist
        ReactUI --> Stage
        ReactUI --> Review
        ReactUI --> AuditTab
        FastAPI <-->|REST API| ReactUI
    end
```

---

## 2. Sequence Diagram: End-to-End Clinical Review Flow

The following sequence outlines what occurs from the moment a radiograph is submitted to when a radiologist approves the diagnosis:

```mermaid
sequenceDiagram
    autonumber
    actor Rad as Radiologist / Clinician
    participant UI as React Frontend (:3000)
    participant API as FastAPI Backend (:8000)
    participant PACS as Orthanc DICOM (:8042)
    participant ML as Inference Engine
    participant DB as SQLite & Audit Chain

    Rad->>UI: Selects DICOM file (or clicks "+ New Demo Study")
    UI->>API: POST /api/upload (multipart form data)
    API->>PACS: Ingest DICOM instance into Orthanc
    PACS-->>API: Returns Orthanc Study UID & Instance UID
    API->>ML: Run process_study() immediately
    ML->>ML: Windowing -> 512x512 Float32 normalization
    ML->>ML: OOD check (Energy score vs -1.666 threshold)
    ML->>ML: DenseNet121 forward pass + MC-Dropout (N=10)
    ML->>ML: Apply Temperature Scaling (T = 1.15)
    ML->>ML: Generate MONAI Grad-CAM Saliency Map
    ML->>DB: Save study, findings, uncertainty, OOD, and scan PNG
    DB-->>API: Persisted
    API-->>UI: Return study details & auto-select in Worklist
    UI->>Rad: Render 512x512 radiograph with Grad-CAM overlay
    Rad->>UI: Adjusts opacity slider & inspects cardiac border
    Rad->>UI: Clicks "Approve" (or "Reject" with comment)
    UI->>API: POST /api/studies/{id}/decision
    API->>DB: Compute SHA-256 Hash Chaining: H_i = SHA256(H_{i-1} || payload)
    API->>DB: Update study status to APPROVED
    API-->>UI: 200 OK (Decision sealed)
    Rad->>UI: Clicks "Audit log" tab -> "Verify hash chain"
    UI->>API: GET /api/audit/verify
    API-->>UI: { valid: true, count: N, message: "Chain intact" }
```

---

## 3. Subsystem Breakdown

### 3.1 Ingestion & PACS Layer (Orthanc)
- **Role**: Acts as the compliant Digital Imaging and Communications in Medicine (DICOM) Picture Archiving and Communication System (PACS).
- **Protocols**: DICOM C-STORE, C-FIND, C-MOVE on port `4242`; REST API on port `8042`.
- **Deduplication Handling**: Orthanc keys studies by `StudyInstanceUID`. Re-uploading an existing file with the same UID returns the existing instance without firing new ingestion events. The frontend and generator script ensure fresh UIDs for new studies.

### 3.2 AI Trust Engine (`ml/inference.py`)
1. **DICOM Ingestion & Windowing**: Extracts pixel data via `pydicom`, applies rescale slope and intercept, and normalizes using 1st and 99th percentiles into standard range $[0.0, 1.0]$ with `np.float32`.
2. **Out-of-Distribution Gating (`ml/ood.py`)**: Computes energy-based score across logits. Identifies corrupted, blank, or non-radiographic scans and issues an OOD warning badge in the UI.
3. **Multi-Label Inference (`ml/model.py`)**: Uses a modified DenseNet121 with dropout ($p=0.2$). Predicts 5 non-exclusive pathologies: Atelectasis, Cardiomegaly, Consolidation, Edema, and Pleural Effusion.
4. **Epistemic Uncertainty via MC-Dropout**: Performs 10 stochastic forward passes with active dropout. Reports standard deviation $\sigma$. High $\sigma$ values flag the case as `AI uncertain`.
5. **Temperature Calibration (`ml/calibrate.py`)**: Raw logits are scaled by $z / T$ ($T = 1.15$) before sigmoid activation, eliminating neural network overconfidence.
6. **Saliency Attribution (`ml/gradcam.py`)**: Computes Grad-CAM activations from the final dense block. Colorizes using the Jet colormap and generates a PNG overlay.
7. **High-Res Stage Generator**: Produces a normalized, high-contrast 512x512 PNG representation of the original scan (`scan_png_b64`), guaranteeing crisp rendering independent of Orthanc thumbnail limitations.

### 3.3 Backend API & Background Worker (`backend/`)
- **FastAPI Core**: Asynchronous REST endpoints with auto-generated OpenAPI documentation.
- **Worker Execution**: In addition to polling Orthanc's `/changes` feed, uploads execute synchronously inside the upload route for instant, zero-latency feedback (< 500 ms).
- **SQLite Database**:
  - `studies`: Tracks `study_id`, `orthanc_id`, `probabilities`, `uncertainty`, `is_ood`, `status`, and `scan_png`.
  - `audit_log`: Append-only cryptographic ledger storing `id`, `prev_hash`, `curr_hash`, `timestamp`, `study_id`, `action`, `user_id`, and `metadata`.

### 3.4 Cryptographic Hash Chain Ledger (`backend/audit.py`)
Each audit entry is linked to its predecessor via SHA-256:
$$H_0 = \text{SHA256}(\text{"GENESIS"})$$
$$H_i = \text{SHA256}(H_{i-1} \parallel \text{Timestamp} \parallel \text{StudyUID} \parallel \text{Action} \parallel \text{User} \parallel \text{Metadata})$$
If any row in the SQLite database is maliciously modified, deleted, or backdated, recalculating the chain reveals the exact row ID where the cryptographic proof fails.

### 3.5 React 18 PACS Viewer (`frontend/`)
- **Triaged Worklist**: Automatically sorts studies so `uncertain` and unreviewed cases appear at the top, ensuring senior radiologists address critical cases first.
- **Center Stage**: Fixed-ratio responsive stage preventing layout collapse.
- **Interactive Opacity Slider**: Blends the radiograph and Grad-CAM heatmap from 0% (pure anatomy) to 100% (pure saliency).
- **Clinical Governance**: Enforces mandatory written explanations before any model recommendation can be rejected.

---

## 4. Failure Mode & Effects Analysis (FMEA)

| Failure Mode | Root Cause | System Mitigation |
|---|---|---|
| **Non-Chest DICOM Uploaded** | User uploads brain MRI or pelvis CT | Energy-based OOD detector flags `OOD: Image looks unlike training data`; AI confidence is flagged. |
| **Model Overconfidence** | Deep CNN softmax/sigmoid overconfidence | Post-hoc Temperature Scaling ($T=1.15$) clamps extreme probabilities to realistic empirical calibration. |
| **Model Uncertainty on Complex Case** | Ambiguous opacities or poor inspiratory effort | MC-Dropout measures high variance; UI badges `AI uncertain` and prioritizes case to top of worklist. |
| **Saliency Artifacts / Shortcuts** | Model focuses on hospital lead marker or pacemakers | Heatmap opacity slider allows radiologist to visually verify that peak attention matches true anatomy. |
| **Audit Log Tampering** | Malicious DB modification to cover clinical error | SHA-256 hash chaining detects altered rows instantly upon verification check. |
