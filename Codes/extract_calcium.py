#!/usr/bin/env python3
"""
Extract a calcium mask from a CT volume using Hounsfield Units (HU).

Supports:
  - DICOM series directory
  - NIfTI (.nii / .nii.gz)

Default "calcium" threshold is HU >= 130 (upper bound 3000 to ignore extreme artifacts).
Saves a binary NIfTI mask and prints basic stats.

Usage examples:
  python extract_calcium.py --mode dicom --input /path/to/dicom_dir --out calcium_mask.nii.gz
  python extract_calcium.py --mode nifti --input ct.nii.gz --out calcium_mask.nii.gz \
      --lower 130 --upper 1000 --min-mm3 1.0
"""

from __future__ import annotations
import argparse
import os
from dataclasses import dataclass
from typing import Tuple, Optional

import numpy as np
import SimpleITK as sitk
import nibabel as nib
from skimage.morphology import ball, remove_small_objects
from skimage.measure import label
from scipy.ndimage import binary_fill_holes, binary_closing
from tqdm import tqdm


@dataclass
class Volume:
    """Holds a 3-D volume and metadata."""
    data_hu: np.ndarray            # shape: (Z, Y, X), float32 HU
    spacing_xyz: Tuple[float, float, float]  # (sx, sy, sz) in mm
    sitk_image: Optional[sitk.Image] = None  # only for DICOM path to preserve geometry


def load_dicom_series_to_hu(dicom_dir: str) -> Volume:
    """
    Load a DICOM CT series using SimpleITK and return HU-valued numpy array.
    SimpleITK applies RescaleSlope/Intercept automatically for CT.
    """
    if not os.path.isdir(dicom_dir):
        raise FileNotFoundError(f"DICOM directory not found: {dicom_dir}")

    reader = sitk.ImageSeriesReader()
    series_ids = reader.GetGDCMSeriesIDs(dicom_dir)
    if not series_ids:
        raise RuntimeError(f"No DICOM series found in: {dicom_dir}")

    # If there are multiple series, use the first by default; customize if needed
    file_names = reader.GetGDCMSeriesFileNames(dicom_dir, series_ids[0])
    reader.SetFileNames(file_names)
    img = reader.Execute()  # HU after rescale by default for CT

    img = sitk.Cast(img, sitk.sitkFloat32)
    arr = sitk.GetArrayFromImage(img)  # (Z, Y, X)
    spacing = img.GetSpacing()         # (sx, sy, sz) in mm
    # SimpleITK spacing is (x,y,z); numpy array is (z,y,x)
    spacing_xyz = (spacing[0], spacing[1], spacing[2])

    return Volume(data_hu=arr.astype(np.float32), spacing_xyz=spacing_xyz, sitk_image=img)


def load_nifti_to_hu(nifti_path: str) -> Volume:
    """
    Load a NIfTI volume. Assumes intensities are already in HU.
    If your NIfTI is not in HU, convert upstream or adjust here.
    """
    if not os.path.isfile(nifti_path):
        raise FileNotFoundError(f"NIfTI not found: {nifti_path}")

    nii = nib.load(nifti_path)
    data = nii.get_fdata(dtype=np.float32)  # (X, Y, Z) in nibabel convention
    # Reorder to (Z, Y, X) to match our processing orientation
    data = np.transpose(data, (2, 1, 0))
    # Extract spacing from header (pixdim); order is (X, Y, Z)
    zooms = nii.header.get_zooms()[:3]
    spacing_xyz = (float(zooms[0]), float(zooms[1]), float(zooms[2]))
    return Volume(data_hu=data.astype(np.float32), spacing_xyz=spacing_xyz, sitk_image=None)


def make_body_mask(vol_hu: np.ndarray) -> np.ndarray:
    """
    Rough body mask: voxels above -300 HU, then 3-D closing, fill holes, keep largest component.
    Returns boolean mask of same shape.
    """
    body = vol_hu > -300.0
    # Gentle cleanup in 3D
    body = binary_closing(body, structure=ball(2))
    body = binary_fill_holes(body)

    # Keep the largest connected component to drop the table & stray air pockets
    lab = label(body, connectivity=3)
    if lab.max() == 0:
        return body  # nothing labeled; fallback

    counts = np.bincount(lab.ravel())
    counts[0] = 0  # ignore background
    largest = counts.argmax()
    body = lab == largest
    return body


def remove_small_by_mm3(mask: np.ndarray, spacing_xyz: Tuple[float, float, float], min_mm3: float) -> np.ndarray:
    """
    Remove connected components smaller than a specified physical volume (mm^3).
    """
    vx_vol = spacing_xyz[0] * spacing_xyz[1] * spacing_xyz[2]  # mm^3
    min_voxels = max(1, int(round(min_mm3 / vx_vol)))
    cleaned = remove_small_objects(mask, min_size=min_voxels, connectivity=3)
    return cleaned


def threshold_calcium(vol_hu: np.ndarray, body_mask: np.ndarray, lower: float, upper: float) -> np.ndarray:
    """
    Threshold HU to get calcium candidates within the body mask.
    """
    cand = (vol_hu >= lower) & (vol_hu <= upper)
    return cand & body_mask


def save_mask_as_nifti(mask_zyx: np.ndarray, spacing_xyz: Tuple[float, float, float],
                       out_path: str, reference_sitk: Optional[sitk.Image] = None) -> None:
    """
    Save boolean mask as NIfTI. If reference_sitk is provided (DICOM path), copy geometry/affine.
    """
    mask_u8 = (mask_zyx.astype(np.uint8))

    if reference_sitk is not None:
        # Use SimpleITK to keep original orientation/spacing/origin/direction from the DICOM
        out_img = sitk.GetImageFromArray(mask_u8)  # expects (Z, Y, X)
        out_img.CopyInformation(reference_sitk)
        sitk.WriteImage(out_img, out_path)
    else:
        # Build a simple affine from spacing; origin at (0,0,0), no rotation
        # We currently have (Z,Y,X); nib expects (X,Y,Z)
        mask_xyz = np.transpose(mask_u8, (2, 1, 0))
        sx, sy, sz = spacing_xyz
        affine = np.diag([sx, sy, sz, 1.0])
        nii = nib.Nifti1Image(mask_xyz, affine=affine)
        nib.save(nii, out_path)


def run(args):
    # Load volume
    if args.mode.lower() == "dicom":
        vol = load_dicom_series_to_hu(args.input)
    elif args.mode.lower() == "nifti":
        vol = load_nifti_to_hu(args.input)
    else:
        raise ValueError("mode must be 'dicom' or 'nifti'")

    hu = vol.data_hu

    # Optional clipping to a reasonable HU range to suppress extreme outliers
    # Typical CT: air ~ -1000, bone up to ~3000 HU
    hu = np.clip(hu, -1024.0, 3071.0, out=hu)

    # Build body mask
    print("Building body mask…")
    body = make_body_mask(hu)

    # Threshold for calcium
    print(f"Thresholding calcium: HU in [{args.lower}, {args.upper}]…")
    cand = threshold_calcium(hu, body, lower=args.lower, upper=args.upper)

    # Remove tiny specks by physical volume
    print(f"Removing components smaller than {args.min_mm3} mm^3…")
    cleaned = remove_small_by_mm3(cand, vol.spacing_xyz, min_mm3=args.min_mm3)

    # Save
    print(f"Saving mask to: {args.out}")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    save_mask_as_nifti(cleaned, vol.spacing_xyz, args.out, reference_sitk=vol.sitk_image)

    # Report basic stats
    vx_vol = vol.spacing_xyz[0] * vol.spacing_xyz[1] * vol.spacing_xyz[2]
    n_vox = int(cleaned.sum())
    total_mm3 = n_vox * vx_vol
    print("==== Summary ====")
    print(f"Voxels in mask   : {n_vox:,}")
    print(f"Voxel size (mm^3): {vx_vol:.3f}")
    print(f"Total volume (mm^3): {total_mm3:.1f}")
    print("Done.")


def parse_args():
    p = argparse.ArgumentParser(description="Extract calcium mask from CT using HU thresholds.")
    p.add_argument("--mode", required=True, choices=["dicom", "nifti"], help="Input type")
    p.add_argument("--input", required=True, help="DICOM directory or NIfTI path")
    p.add_argument("--out", required=True, help="Output NIfTI mask (.nii or .nii.gz)")
    p.add_argument("--lower", type=float, default=130.0, help="Lower HU threshold for calcium")
    p.add_argument("--upper", type=float, default=3000.0, help="Upper HU threshold for calcium")
    p.add_argument("--min-mm3", type=float, default=1.0, help="Minimum component volume to keep (mm^3)")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
