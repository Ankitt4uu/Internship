"""Inspect DICOM metadata, pixel characteristics, and modality tags.

Usage:
    python scripts/inspect_dicom.py synthetic.dcm
    python scripts/inspect_dicom.py path/to/patient.dcm
"""
import sys
import pydicom
import numpy as np


def inspect(dcm_path):
    print("=" * 60)
    print(f"DICOM Inspection: {dcm_path}")
    print("=" * 60)
    try:
        ds = pydicom.dcmread(dcm_path)
    except Exception as e:
        print(f"Error reading file as DICOM: {e}")
        return

    # 1. Core Header Attributes
    print("\n[1] METADATA & PATIENT IDENTIFIERS")
    print(f"  Patient ID:               {getattr(ds, 'PatientID', 'N/A')}")
    print(f"  Patient Name:             {getattr(ds, 'PatientName', 'N/A')}")
    print(f"  Patient Sex:              {getattr(ds, 'PatientSex', 'N/A')}")
    print(f"  Modality:                 {getattr(ds, 'Modality', 'N/A')} (CR/DX=Chest Radiograph, CT=Computed Tomography, MR=Magnetic Resonance)")
    print(f"  View Position:            {getattr(ds, 'ViewPosition', 'N/A')} (PA=Posteroanterior, AP=Anteroposterior, LAT=Lateral)")
    print(f"  Study Date:               {getattr(ds, 'StudyDate', 'N/A')}")
    print(f"  Study Instance UID:       {getattr(ds, 'StudyInstanceUID', 'N/A')}")
    print(f"  SOP Class UID:            {getattr(ds, 'SOPClassUID', 'N/A')}")

    # 2. Imaging & Pixel Attributes
    print("\n[2] IMAGE ENCODING & DIMENSIONS")
    print(f"  Dimensions:               {getattr(ds, 'Rows', '?')} x {getattr(ds, 'Columns', '?')}")
    print(f"  Samples Per Pixel:        {getattr(ds, 'SamplesPerPixel', '1')}")
    print(f"  Photometric Interpr.:     {getattr(ds, 'PhotometricInterpretation', 'N/A')} (MONOCHROME1=0 is White, MONOCHROME2=0 is Black)")
    print(f"  Bits Allocated / Stored:  {getattr(ds, 'BitsAllocated', '?')} / {getattr(ds, 'BitsStored', '?')}")
    print(f"  High Bit:                 {getattr(ds, 'HighBit', '?')}")
    print(f"  Pixel Representation:     {getattr(ds, 'PixelRepresentation', '?')} (0=unsigned, 1=signed)")
    print(f"  Rescale Slope/Intercept:  {getattr(ds, 'RescaleSlope', '1.0')} / {getattr(ds, 'RescaleIntercept', '0.0')}")
    print(f"  Window Center / Width:    {getattr(ds, 'WindowCenter', 'N/A')} / {getattr(ds, 'WindowWidth', 'N/A')}")

    # 3. Pixel Array Statistics
    if hasattr(ds, "pixel_array"):
        arr = ds.pixel_array.astype(np.float32)
        print("\n[3] RAW PIXEL VALUES")
        print(f"  Array shape:              {arr.shape}")
        print(f"  Data type:                {ds.pixel_array.dtype}")
        print(f"  Min value:                {arr.min():.2f}")
        print(f"  Max value:                {arr.max():.2f}")
        print(f"  Mean +/- Std:             {arr.mean():.2f} +/- {arr.std():.2f}")

        # Check normalization
        lo, hi = np.percentile(arr, [1, 99])
        norm = np.clip((arr - lo) / (hi - lo + 1e-8), 0, 1)
        print(f"  Normalized [0, 1] Mean:   {norm.mean():.3f} (Plausible CXR range: 0.05 - 0.95)")
        print(f"  Normalized [0, 1] Std:    {norm.std():.3f}  (Plausible CXR range: 0.03 - 0.45)")
    else:
        print("\n[3] No pixel array found in dataset.")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "synthetic.dcm"
    inspect(target)
