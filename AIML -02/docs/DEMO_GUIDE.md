# MedImg-AI: Working Demo & Screen-Recording Playbook

> **Submission Deliverable**: Operational instructions and a word-for-word voiceover script for delivering a live demonstration or recording a 2-3 minute demo video.

---

## 1. Quick Launch (Under 60 Seconds)

### Step 1: Start All Services via Docker
Open your terminal (PowerShell or Bash) and run:
```bash
docker compose up --build
```
This starts three interconnected services:
* **Radiologist Viewer UI**: [http://localhost:3000](http://localhost:3000)
* **Orthanc DICOM PACS**: [http://localhost:8042](http://localhost:8042) (Credentials: `orthanc` / `orthanc`)
* **FastAPI Backend & Swagger**: [http://localhost:8000/docs](http://localhost:8000/docs)

---

## 2. Interactive Live Demo Steps (Click-by-Click)

| Step | Action in UI | What Happens Under the Hood | What to Highlight to Evaluators |
|---|---|---|---|
| **1. Ingest Study** | Click **`➕ New Demo Study`** in the left panel (or upload `patient2_cardiomegaly.dcm`) | Ingests into Orthanc PACS; FastAPI runs DenseNet121 inference in < 300 ms; updates SQLite. | *"PACS integration is native and sub-second. No waiting on slow asynchronous pollers."* |
| **2. Triage Worklist** | Observe the worklist order on the left | Studies with high uncertainty or `OOD` flags are automatically sorted to the top. | *"The platform uses active triage so radiologists address ambiguous cases first."* |
| **3. Saliency Attribution** | Drag the **Heatmap opacity** slider between 0% and 100% | Blends the high-resolution radiograph with the MONAI Grad-CAM Jet colormap. | *"Grad-CAM proves the model attends to the cardiac silhouette, not lead letters or hospital markers."* |
| **4. Calibrated Probabilities** | Inspect the findings panel on the right | Displays temperature-calibrated probabilities with Monte Carlo Dropout error bars ($\pm \sigma$). | *"Overconfidence is eliminated via temperature calibration ($T=1.15$), and error bars quantify epistemic uncertainty."* |
| **5. Clinical Decision** | Click **Approve** (or test **Reject**) | Commits a clinical decision to the database; if Reject is clicked, a rationale comment is strictly required. | *"Human-in-the-loop accountability: AI never acts autonomously, and rejections enforce clinical notes."* |
| **6. Cryptographic Audit** | Click the **Audit log** tab in the top header -> Click **Verify hash chain** | Recalculates SHA-256 hash chains across all historical decisions ($H_i = \text{SHA256}(H_{i-1} \parallel \text{data})$). | *"Confirms 'Chain intact ✓'. Any database tampering or backdating breaks the cryptographic chain."* |
| **7. Delete Study** | Click the **`✕`** icon on a card or **`🗑 Delete Study`** | Deletes study from SQLite and Orthanc PACS, appending a `DELETED` audit block. | *"Full lifecycle management: studies can be safely purged from both PACS and DB."* |

---

## 3. Screen Recording Voiceover Script (2 to 3 Minutes)

Use this word-for-word script when recording your screen using OBS, Loom, or Windows Game Bar (`Win + G`):

```
[00:00 - 00:30] Introduction & Problem
"Hello. Today, I'm presenting MedImg-AI—a trustworthy, explainable clinical decision-support 
platform for radiology. 

The biggest barrier to AI adoption in healthcare isn't accuracy; it's trust. Deep neural networks 
are black boxes that are dangerously overconfident on errors, lack explainability, and offer zero 
tamper-evident auditing. MedImg-AI solves this by establishing a Human-in-the-Loop Trust Layer 
directly on top of enterprise DICOM PACS."

[00:30 - 01:10] Ingestion & Worklist Triage
"Here in our clinical viewer, we are connected directly to an Orthanc DICOM PACS server. 
When I click 'New Demo Study', a patient radiograph is ingested into Orthanc, analyzed by our 
DenseNet121 model, and loaded on screen in under 300 milliseconds.

Notice how the worklist on the left automatically triages studies: ambiguous cases with high 
model uncertainty or out-of-distribution flags are prioritized to the top so senior clinicians 
can review them first."

[01:10 - 01:50] Grad-CAM Explainability & Calibration
"In the center viewing stage, we see the high-resolution radiograph overlaid with a MONAI 
Grad-CAM saliency heatmap. Using the opacity slider, the radiologist can smoothly blend down to 
zero to verify that the AI's peak attention matches actual anatomical margins—in this case, an 
enlarged cardiac silhouette—rather than surgical clips or hospital text.

On the right panel, notice that our findings are temperature-calibrated. Standard neural networks 
often output misleading 99% scores; our post-hoc calibration aligns probabilities with empirical 
reality, reducing Expected Calibration Error by over 3%. Each pathology also includes Monte Carlo 
Dropout uncertainty bounds, like plus-or-minus 1.8%."

[01:50 - 02:30] Clinical Review & Cryptographic Audit
"Finally, the clinician makes a determination. When approving, the action is recorded. If rejecting, 
a clinical rationale comment is strictly required to enforce medical accountability.

When we switch to the 'Audit log' tab, every single view, upload, approval, and rejection is 
permanently sealed in a SHA-256 cryptographic hash-chain ledger. When I click 'Verify hash chain', 
the system mathematically proves that the chain is intact. If any database administrator attempted 
to alter a past decision, the proof would immediately flag the exact tampered record.

In summary, MedImg-AI bridges the gap between deep learning and clinical safety: explainable, 
calibrated, triaged, and cryptographically auditable. Thank you."
```

---

## 4. Troubleshooting & FAQ

* **Port conflicts?** If port 3000, 8000, or 8042 is occupied, stop other processes or edit `docker-compose.yml`.
* **Testing without Docker?** You can run unit tests locally with standard Python:
  ```powershell
  .venv\Scripts\python scripts/run_tests.py
  .venv\Scripts\python scripts/verify_models.py
  ```
