import base64, json, os, requests
from fastapi import FastAPI, Header, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel
from . import audit, worker
from .db import conn

ORTHANC, AUTH = worker.ORTHANC, worker.AUTH
app = FastAPI(title="MedImg-AI", description="FOR EDUCATION ONLY. NOT FOR CLINICAL USE.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
db = conn()
DISCLAIMER = "For education only. Not for clinical use."


@app.on_event("startup")
def _start():
    worker.start()


class Decision(BaseModel):
    decision: str  # APPROVED | REJECTED | EDITED
    comment: str = ""
    edited_label: str | None = None


@app.get("/api/health")
def health():
    return {"ok": True, "disclaimer": DISCLAIMER, "demo_mode": worker.engine().demo}


@app.get("/api/studies")
def studies(triage: bool = False):
    out = []
    for sid, created, status, result, decision in db.execute("SELECT study_id,created,status,result,decision FROM studies ORDER BY created DESC"):
        r = json.loads(result)
        out.append({"study_id": sid, "created": created, "status": status, "decision": decision,
                    "ai_uncertain": r.get("ai_uncertain", False), "top_finding": r.get("top_finding"),
                    "ood_warning": r.get("ood_warning", False)})
    if triage:
        out.sort(key=lambda s: (s["decision"] is not None, not s["ai_uncertain"], -s["created"]))
    else:
        out.sort(key=lambda s: -s["created"])  # Stable chronological order: newest first
    return out



@app.get("/api/studies/{sid}")
def study(sid: str, x_user: str = Header("anonymous")):
    row = db.execute("SELECT result,status,decision,comment,decided_by,instance_id FROM studies WHERE study_id=?", (sid,)).fetchone()
    if not row:
        raise HTTPException(404, "study not found")
    r = json.loads(row[0]); r.pop("heatmap_png_b64", None)
    audit.append(db, x_user, sid, "VIEWED")
    return {"study_id": sid, "status": row[1], "decision": row[2], "comment": row[3], "decided_by": row[4], "result": r, "disclaimer": DISCLAIMER}


@app.get("/api/studies/{sid}/image")
def image(sid: str):
    row = db.execute("SELECT result, instance_id FROM studies WHERE study_id=?", (sid,)).fetchone()
    if not row:
        raise HTTPException(404)
    # Prefer high-resolution scan directly from inference
    try:
        r_dict = json.loads(row[0]) if row[0] else {}
        b64 = r_dict.get("scan_png_b64")
        if b64:
            return Response(base64.b64decode(b64), media_type="image/png")
    except Exception:
        pass
    # Fallback to Orthanc preview
    inst = row[1]
    if inst:
        r = requests.get(f"{ORTHANC}/instances/{inst}/preview", auth=AUTH, timeout=30)
        if r.status_code == 200:
            return Response(r.content, media_type="image/png")
    raise HTTPException(404, "no scan image available")



@app.get("/api/studies/{sid}/heatmap")
def heatmap(sid: str):
    row = db.execute("SELECT result FROM studies WHERE study_id=?", (sid,)).fetchone()
    if not row:
        raise HTTPException(404)
    b64 = json.loads(row[0]).get("heatmap_png_b64")
    if not b64:
        raise HTTPException(404, "no heatmap")
    return Response(base64.b64decode(b64), media_type="image/png")


@app.post("/api/studies/{sid}/decision")
def decide(sid: str, d: Decision, x_user: str = Header("anonymous")):
    if d.decision not in ("APPROVED", "REJECTED", "EDITED"):
        raise HTTPException(400, "invalid decision")
    if d.decision == "REJECTED" and not d.comment.strip():
        raise HTTPException(400, "a comment is required when rejecting")
    row = db.execute("SELECT result FROM studies WHERE study_id=?", (sid,)).fetchone()
    if not row:
        raise HTTPException(404)
    mv = json.loads(row[0]).get("model_version", "")
    db.execute("UPDATE studies SET decision=?, decided_by=?, comment=? WHERE study_id=?", (d.decision, x_user, d.comment, sid)); db.commit()
    detail = f"{d.comment} | edited_label={d.edited_label}" if d.edited_label else d.comment
    return {"hash": audit.append(db, x_user, sid, d.decision, detail, mv)}


@app.post("/api/studies/{sid}/reprocess")
def reprocess(sid: str, x_user: str = Header("anonymous")):
    worker.process_study(db, sid, force=True)
    return {"ok": True}


@app.post("/api/upload")
async def upload(file: UploadFile = File(...), x_user: str = Header("anonymous")):
    raw = await file.read()
    r = requests.post(f"{ORTHANC}/instances", data=raw, auth=AUTH, headers={"Content-Type": "application/dicom"}, timeout=60)
    data = r.json()
    parent_study = data.get("ParentStudy")
    if parent_study:
        try:
            worker.process_study(db, parent_study, force=True)
        except Exception as e:
            print("Immediate upload processing error:", e)
    audit.append(db, x_user, parent_study or "?", "UPLOAD", file.filename)
    return {"ok": True, "study_id": parent_study, "orthanc": data}


@app.post("/api/demo/generate-study")
def generate_demo_study(pathology: str = "random", x_user: str = Header("anonymous")):
    import datetime, io, numpy as np, pydicom
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import generate_uid, ExplicitVRLittleEndian
    
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    
    study_uid = generate_uid()
    series_uid = generate_uid()
    pid = f"PATIENT-{np.random.randint(1000, 9999)}"
    
    ds = FileDataset("sample.dcm", {}, file_meta=meta, preamble=b"\0" * 128)
    ds.PatientName = f"DEMO^{pid}"
    ds.PatientID = pid
    ds.Modality = "DX"
    ds.ViewPosition = str(np.random.choice(["PA", "AP"]))
    ds.StudyInstanceUID = study_uid
    ds.SeriesInstanceUID = series_uid
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.StudyDate = datetime.date.today().strftime("%Y%m%d")
    
    yy, xx = np.mgrid[:512, :512]
    chest = np.exp(-(((xx - 256) / 190) ** 2 + ((yy - 256) / 230) ** 2))
    
    chosen = pathology
    if chosen == "random":
        chosen = str(np.random.choice(["normal", "cardiomegaly", "effusion", "edema"]))
        
    heart_w = 125 if chosen == "cardiomegaly" else 75
    heart = np.exp(-(((xx - 280) / heart_w) ** 2 + ((yy - 290) / 75) ** 2))
    left_lung = np.exp(-(((xx - 170) / 60) ** 2 + ((yy - 240) / 110) ** 2))
    right_lung = np.exp(-(((xx - 340) / 60) ** 2 + ((yy - 240) / 110) ** 2))
    effusion = np.exp(-(((xx - 350) / 70) ** 2 + ((yy - 380) / 45) ** 2)) if chosen == "effusion" else 0.0
    edema = np.exp(-(((xx - 256) / 140) ** 2 + ((yy - 250) / 60) ** 2)) * 0.4 if chosen == "edema" else 0.0
    
    img_f = (chest * 0.4 + (1.0 - (left_lung + right_lung) * 0.6) * 0.35 + heart * 0.35 + effusion * 0.4 + edema)
    noise = np.random.default_rng().normal(0, 0.03, (512, 512))
    img = np.clip((img_f + noise) * 3000, 0, 4095).astype("uint16")
    
    ds.Rows, ds.Columns, ds.SamplesPerPixel = 512, 512, 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 12, 11, 0
    ds.PixelData = img.tobytes()
    
    buf = io.BytesIO()
    ds.save_as(buf)
    raw = buf.getvalue()
    
    r = requests.post(f"{ORTHANC}/instances", data=raw, auth=AUTH, headers={"Content-Type": "application/dicom"}, timeout=60)
    data = r.json()
    parent_study = data.get("ParentStudy")
    if parent_study:
        try:
            worker.process_study(db, parent_study, force=True)
        except Exception as e:
            print("Immediate demo processing error:", e)
    audit.append(db, x_user, parent_study or "?", "DEMO_GENERATE", f"Pathology={chosen}")
    return {"ok": True, "study_id": parent_study, "patient_id": pid, "pathology": chosen, "orthanc": data}


@app.delete("/api/studies/{sid}")
def delete_study(sid: str, x_user: str = Header("anonymous")):
    db.execute("DELETE FROM studies WHERE study_id=?", (sid,))
    db.commit()
    try:
        requests.delete(f"{ORTHANC}/studies/{sid}", auth=AUTH, timeout=10)
    except Exception:
        pass
    audit.append(db, x_user, sid, "DELETED", "Study deleted by user")
    return {"ok": True, "deleted": sid}




@app.get("/api/audit")
def audit_rows():
    return audit.rows(db)


@app.get("/api/audit/verify")
def audit_verify():
    return audit.verify(db)
