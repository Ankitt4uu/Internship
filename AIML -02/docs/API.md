# MedImg-AI REST API Specification

> **Base URL**: `http://localhost:8000/api`  
> **Interactive Swagger UI**: `http://localhost:8000/docs`  
> **ReDoc Documentation**: `http://localhost:8000/redoc`

All endpoints accept and return JSON unless otherwise specified (e.g. image previews return `image/png`).

---

## 1. Authentication & Headers

In this demonstration environment, user identity is passed via the custom header:
```http
X-User: radiologist1
```
*If omitted, defaults to `demo_radiologist`.*

---

## 2. API Endpoints

### 2.1 System Health
`GET /api/health`

Returns operational status, model configuration, and clinical disclaimers.

#### Response: `200 OK`
```json
{
  "status": "ok",
  "disclaimer": "FOR EDUCATION ONLY. NOT FOR CLINICAL USE.",
  "demo_mode": false,
  "model": "cls-v1 (DenseNet121)",
  "orthanc_url": "http://orthanc:8042"
}
```

---

### 2.2 Studies & Worklist

#### `GET /api/studies`
Retrieves the triaged worklist of all ingested studies. Studies with `is_uncertain=true` or unreviewed status (`NEW`) are sorted to the top.

#### Response: `200 OK`
```json
[
  {
    "id": "55926fe5-a883b197-...",
    "orthanc_id": "55926fe5-a883b197-...",
    "created": "2026-11-24T11:42:00Z",
    "status": "APPROVED",
    "has_ai": true,
    "is_uncertain": false,
    "is_ood": false,
    "decision": "APPROVED",
    "decision_user": "radiologist1"
  }
]
```

---

#### `GET /api/studies/{id}`
Returns granular AI predictions, calibrated probabilities, uncertainty ranges, and clinical review status for a specific study. Accessing this endpoint automatically logs a `VIEWED` action in the cryptographic audit ledger.

#### Response: `200 OK`
```json
{
  "id": "55926fe5-a883b197-...",
  "status": "APPROVED",
  "created": "2026-11-24T11:42:00Z",
  "probabilities": {
    "Atelectasis": 0.421,
    "Cardiomegaly": 0.843,
    "Consolidation": 0.112,
    "Edema": 0.089,
    "Pleural Effusion": 0.154
  },
  "uncertainty": {
    "Atelectasis": 0.031,
    "Cardiomegaly": 0.018,
    "Consolidation": 0.024,
    "Edema": 0.012,
    "Pleural Effusion": 0.027
  },
  "is_uncertain": false,
  "is_ood": false,
  "model_version": "cls-v1",
  "decision": "APPROVED",
  "decision_user": "radiologist1",
  "decision_comment": null
}
```

---

#### `GET /api/studies/{id}/image`
Returns the high-resolution, windowed $512 \times 512$ chest radiograph preview.
- **Content-Type**: `image/png`
- **Source**: Directly serves the normalized inference frame (`scan_png_b64`) or proxies Orthanc instance preview.

---

#### `GET /api/studies/{id}/heatmap`
Returns the MONAI Grad-CAM saliency heatmap overlay for the study.
- **Content-Type**: `image/png`
- **Colormap**: Jet colormap with transparent alpha channel for real-time opacity blending in the frontend stage.

---

#### `POST /api/studies/{id}/decision`
Records a radiologist's formal clinical determination. This operation commits an immutable, SHA-256 hashed entry into the audit log.

#### Request Body:
```json
{
  "decision": "APPROVED",
  "comment": "Confirmed enlarged cardiac silhouette exceeding 50% cardiothoracic ratio."
}
```
*Note: If `decision` is `REJECTED`, the `comment` field is **strictly mandatory** to ensure clinical accountability.*

#### Response: `200 OK`
```json
{
  "status": "ok",
  "study_id": "55926fe5-a883b197-...",
  "decision": "APPROVED",
  "user": "radiologist1"
}
```

---

#### `DELETE /api/studies/{id}`
Permanently deletes a study from both the application database and the Orthanc PACS server. Records a `DELETED` entry in the audit ledger.

#### Response: `200 OK`
```json
{
  "status": "deleted",
  "study_id": "55926fe5-a883b197-..."
}
```

---

### 2.3 Upload & Demo Ingestion

#### `POST /api/upload`
Uploads a clinical DICOM (`.dcm`) file. The backend forwards the file to Orthanc PACS, runs the inference engine immediately, and returns the analyzed study.

- **Request**: Multipart Form Data (`file: <binary>`)

#### Response: `200 OK`
```json
{
  "status": "ok",
  "orthanc_id": "31b40dc0-441f71a4-...",
  "study_id": "31b40dc0-441f71a4-...",
  "processed": true
}
```

---

#### `POST /api/demo/generate-study`
Generates a brand-new synthetic chest radiograph with a unique DICOM `StudyInstanceUID`, ingests it into Orthanc, runs inference, and returns the study. Used for instant demonstration without external files.

#### Response: `200 OK`
```json
{
  "status": "ok",
  "study_id": "a904d98a-23bb4f42-...",
  "pathology": "Cardiomegaly",
  "processed": true
}
```

---

### 2.4 Cryptographic Audit Ledger

#### `GET /api/audit`
Returns the recent audit events sealed in the SHA-256 hash-chain ledger.

#### Response: `200 OK`
```json
[
  {
    "id": 12,
    "prev_hash": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "curr_hash": "a1b2c3d4e5f6...",
    "timestamp": "2026-11-24T11:45:10Z",
    "study_id": "55926fe5-a883b197-...",
    "action": "APPROVED",
    "user_id": "radiologist1",
    "metadata": "{\"comment\": null}"
  }
]
```

---

#### `GET /api/audit/verify`
Performs a cryptographic proof verification across the entire audit ledger from genesis to the latest record.

#### Response (Intact): `200 OK`
```json
{
  "valid": true,
  "count": 12,
  "message": "Audit chain intact. All 12 blocks verified."
}
```

#### Response (Tampered): `200 OK`
```json
{
  "valid": false,
  "broken_at_id": 4,
  "expected_hash": "4f9d2...",
  "found_hash": "9c1a0...",
  "message": "Hash chain integrity violation at block ID 4!"
}
```
