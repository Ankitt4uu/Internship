"""Convert any clinical medical image (PNG, JPG, BMP) into a standard DICOM file.

Allows you to take real chest X-rays from NIH, CheXpert, Radiopaedia, or hospital PACS,
and upload them directly into Orthanc and the MedImg-AI Viewer.

Usage:
    # 1. Convert a single real chest X-ray:
    python scripts/convert_image_to_dicom.py --input real_chest.png --output real_patient.dcm --name "REAL^PATIENT_01" --view PA

    # 2. Batch convert all images in a folder:
    python scripts/convert_image_to_dicom.py --folder path/to/images/
"""
import argparse
import datetime
import os
import sys
import numpy as np
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import generate_uid, ExplicitVRLittleEndian


def load_image(filepath):
    """Load image array as 2D grayscale float32 [0, 1]."""
    try:
        from PIL import Image
        img = Image.open(filepath).convert("L")
        return np.array(img, dtype=np.float32) / 255.0
    except ImportError:
        pass

    # Standard library fallback for uncompressed grayscale PNG or raw bytes
    import struct, zlib
    with open(filepath, "rb") as f:
        data = f.read()

    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        # Minimal PNG IDAT extractor
        pos = 8
        w, h = 0, 0
        idat_chunks = []
        bit_depth = 8
        color_type = 0
        while pos < len(data):
            length = struct.unpack(">I", data[pos:pos+4])[0]
            chunk_type = data[pos+4:pos+8]
            chunk_data = data[pos+8:pos+8+length]
            pos += 12 + length
            if chunk_type == b"IHDR":
                w, h, bit_depth, color_type = struct.unpack(">IIBB", chunk_data[:10])
            elif chunk_type == b"IDAT":
                idat_chunks.append(chunk_data)
            elif chunk_type == b"IEND":
                break
        
        raw = zlib.decompress(b"".join(idat_chunks))
        # Handle 8-bit grayscale (color_type 0)
        stride = 1 + w if color_type == 0 else 1 + w * 3
        lines = []
        for y in range(h):
            row = raw[y * stride + 1 : (y + 1) * stride]
            if color_type == 0:
                lines.append(np.frombuffer(row, dtype=np.uint8))
            else:
                rgb = np.frombuffer(row, dtype=np.uint8).reshape(-1, 3)
                gray = (rgb[:, 0] * 0.299 + rgb[:, 1] * 0.587 + rgb[:, 2] * 0.114).astype(np.uint8)
                lines.append(gray)
        return np.array(lines, dtype=np.float32) / 255.0

    raise RuntimeError(f"Could not load image '{filepath}'. Please run: pip install pillow")


def convert_image(input_path, output_path, patient_name="REAL^PATIENT", patient_id="CLINICAL_001", view="PA"):
    arr = load_image(input_path)
    h, w = arr.shape
    
    # Scale to 16-bit dynamic range for medical DICOM
    uint16_img = (np.clip(arr, 0, 1) * 4095).astype(np.uint16)
    
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1"  # Digital X-Ray Image Storage - For Presentation
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    
    ds = FileDataset(output_path, {}, file_meta=meta, preamble=b"\0" * 128)
    ds.PatientName = patient_name
    ds.PatientID = patient_id
    ds.Modality = "DX"
    ds.ViewPosition = view
    ds.StudyInstanceUID = generate_uid()
    ds.SeriesInstanceUID = generate_uid()
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.StudyDate = datetime.date.today().strftime("%Y%m%d")
    
    ds.Rows, ds.Columns = h, w
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 12
    ds.HighBit = 11
    ds.PixelRepresentation = 0
    ds.RescaleSlope = "1.0"
    ds.RescaleIntercept = "0.0"
    ds.PixelData = uint16_img.tobytes()
    
    ds.save_as(output_path)
    print(f"Successfully converted '{input_path}' -> '{output_path}'")
    print(f"  Dimensions: {w}x{h} | Patient: {patient_name} | UID: {ds.StudyInstanceUID[:25]}...")


def main():
    p = argparse.ArgumentParser(description="Convert standard medical images into valid DICOM files")
    p.add_argument("--input", "-i", help="Path to input image file (PNG, JPG, BMP)")
    p.add_argument("--output", "-o", help="Path to output .dcm file")
    p.add_argument("--folder", "-f", help="Folder containing images to batch convert")
    p.add_argument("--name", default="CLINICAL^PATIENT", help="Patient name for DICOM metadata")
    p.add_argument("--id", default="P9001", help="Patient ID")
    p.add_argument("--view", choices=["PA", "AP", "LAT"], default="PA", help="Radiographic view")
    args = p.parse_args()

    if args.folder:
        exts = (".png", ".jpg", ".jpeg", ".bmp")
        files = [f for f in os.listdir(args.folder) if f.lower().endswith(exts)]
        print(f"Found {len(files)} images in {args.folder}. Converting to DICOM...")
        for i, fname in enumerate(files):
            in_file = os.path.join(args.folder, fname)
            out_file = os.path.splitext(in_file)[0] + ".dcm"
            convert_image(in_file, out_file, patient_name=f"PATIENT^{i+1:03d}", patient_id=f"REAL_{i+1:03d}", view=args.view)
    elif args.input:
        out = args.output or (os.path.splitext(args.input)[0] + ".dcm")
        convert_image(args.input, out, args.name, args.id, args.view)
    else:
        p.print_help()


if __name__ == "__main__":
    main()
