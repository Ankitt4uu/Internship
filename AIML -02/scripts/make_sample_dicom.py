"""Creates synthetic DICOM files with unique StudyInstanceUIDs and anatomical variations.

Usage:
    python scripts/make_sample_dicom.py
"""
import os
import datetime
import numpy as np
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import generate_uid, ExplicitVRLittleEndian


def make_dicom(filename, patient_id, patient_name, pathology="normal", view="PA"):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    
    ds = FileDataset(filename, {}, file_meta=meta, preamble=b"\0" * 128)
    ds.PatientName = patient_name
    ds.PatientID = patient_id
    ds.Modality = "DX"
    ds.ViewPosition = view
    ds.StudyInstanceUID = generate_uid()
    ds.SeriesInstanceUID = generate_uid()
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.StudyDate = datetime.date.today().strftime("%Y%m%d")
    
    # Generate realistic simulated chest radiograph
    yy, xx = np.mgrid[:512, :512]
    chest = np.exp(-(((xx - 256) / 190) ** 2 + ((yy - 256) / 230) ** 2))
    
    # Heart shadow
    heart_w = 135 if pathology == "cardiomegaly" else 75
    heart = np.exp(-(((xx - 280) / heart_w) ** 2 + ((yy - 290) / 75) ** 2))
    
    # Lungs (radiolucent = darker)
    left_lung = np.exp(-(((xx - 170) / 60) ** 2 + ((yy - 240) / 110) ** 2))
    right_lung = np.exp(-(((xx - 340) / 60) ** 2 + ((yy - 240) / 110) ** 2))
    
    # Effusion (radiopaque density in lower costophrenic region)
    effusion = np.exp(-(((xx - 350) / 75) ** 2 + ((yy - 380) / 50) ** 2)) if pathology == "effusion" else 0.0
    
    base = (chest * 0.4 + (1.0 - (left_lung + right_lung) * 0.6) * 0.35 + heart * 0.35 + effusion * 0.45)
    noise = np.random.default_rng().normal(0, 0.025, (512, 512))
    img = np.clip((base + noise) * 3200, 0, 4095).astype("uint16")
    
    ds.Rows, ds.Columns, ds.SamplesPerPixel = 512, 512, 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 12, 11, 0
    ds.PixelData = img.tobytes()
    ds.save_as(filename)
    print(f"Created {filename:<25} (Patient: {patient_name}, Pathology: {pathology}, UID: {ds.StudyInstanceUID[:24]}...)")


def main():
    print("Generating diverse synthetic DICOM files with unique StudyInstanceUIDs...\n")
    make_dicom("synthetic.dcm", "0001", "SYNTH^RANDOM", pathology="random")
    make_dicom("patient1_normal.dcm", "P1001", "PATIENT^NORMAL", pathology="normal", view="PA")
    make_dicom("patient2_cardiomegaly.dcm", "P1002", "PATIENT^CARDIOMEGALY", pathology="cardiomegaly", view="PA")
    make_dicom("patient3_effusion.dcm", "P1003", "PATIENT^EFFUSION", pathology="effusion", view="AP")
    print("\nAll sample DICOM files generated with unique UIDs successfully!")


if __name__ == "__main__":
    main()
