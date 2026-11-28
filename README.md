# AI/ML Engineering Internship Projects

**Author:** Ankit Bhattacharjee

This repository contains both end-to-end AI/ML engineering projects delivered during the internship, including source code, trained model artifacts, generated outputs, evaluation reports, presentation decks, and reflection reports.

---

## Projects

| Folder | Project | Summary | Key Entry Points |
|---|---|---|---|
| **[`AIML -02/`](AIML%20-02/README.md)** | **MedImg-AI: Trustworthy Medical Imaging Review Platform** | Explainable chest radiograph classification (DenseNet121) & 3D CT segmentation (MONAI 3D U-Net) with Grad-CAM saliency, temperature calibration, MC-Dropout uncertainty, energy-based OOD gating, Orthanc DICOM PACS integration, FastAPI backend, React 18 viewer, and SHA-256 hash-chain audit ledger. | - [Project README](AIML%20-02/README.md)<br>- [Architecture](AIML%20-02/docs/ARCHITECTURE.md)<br>- [Test & Evaluation Report](AIML%20-02/docs/TEST_AND_EVALUATION_REPORT.md)<br>- [Demo Guide](AIML%20-02/docs/DEMO_GUIDE.md)<br>- [Intern Reflection](AIML%20-02/docs/INTERN_REFLECTION.md)<br>- [Presentation Outline](AIML%20-02/docs/PRESENTATION_OUTLINE.md) |
| **[`AIML -04/`](AIML%20-04/README.md)** | **Autonomous Driving Vision Perception Stack** | Real-time monocular vision pipeline combining YOLO11 object detection, ByteTrack multi-object tracking, MiDaS monocular depth with online pinhole scale calibration, classical OpenCV & SegFormer lane detection, ONNX/TensorRT FP16 acceleration, ROS2 Humble nodes, and closed-loop CARLA emergency braking. | - [Project README](AIML%20-04/README.md)<br>- [Architecture](AIML%20-04/docs/architecture.md)<br>- [Test Results & Benchmarks](AIML%20-04/docs/test_results_and_benchmarks.md)<br>- [Final Presentation Deck](AIML%20-04/docs/final_presentation_deck.md)<br>- [Intern Reflection](AIML%20-04/docs/reflection_ankit.md)<br>- [Annotated Demo Video](AIML%20-04/output/demo_annotated.mp4) |

---

## Repository Structure

```text
Internship/
├── AIML -02/                  # MedImg-AI platform (code, models/, synthetic data/, docs/)
├── AIML -04/                  # Autonomous Driving Perception Stack (code, output/, outputs/, docs/)
├── .gitignore                 # Root ignore rules for local environments, build caches, and OS files
└── README.md                  # Internship portfolio overview
```

---

## Included Artifacts & Ignored Local Files

- **Included:** All trained weights (`AIML -02/models/*.pt`, `AIML -04/output/best.pt`, `best.onnx`, `best.engine`), generated synthetic data (`AIML -02/data/raw/synthetic/`, `AIML -02/data/processed/labels.csv`), output videos/benchmarks/comparisons (`AIML -04/output/`, `AIML -04/outputs/`), and all documentation/presentations.
- **Ignored:** Only environment-specific and auto-generated local artifacts (`.venv/`, `__pycache__/`, `*.pyc`, `*.egg-info/`).
