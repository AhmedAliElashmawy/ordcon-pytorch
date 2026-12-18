"""
OrdCon Cloud Data Preparation Script (Google Colab)
-------------------------------------------------------------------
Aligns facial images using dlib 68-point landmarks based on eye positions,
resizes to 128x128 (matching OrdCon Section IV.B.1), generates identity-disjoint
CSV splits, and packs each dataset into a single uncompressed .tar archive for
fast Google Drive -> Colab A100 I/O.

Usage in Colab:
    !pip install -r requirements.txt
    !python data/prepare_datasets.py \
        --dataset agedb \
        --raw_dir /content/raw/AgeDB \
        --out_dir /content/drive/MyDrive/ordcon_data
"""

import argparse
import bz2
import os
import re
import shutil
import tarfile
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import dlib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from tqdm import tqdm

LANDMARK_URL = "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

# Process-local dlib handles initialized once per worker process
_WORKER_DETECTOR = None
_WORKER_PREDICTOR = None


def default_predictor_path() -> Path:
    """Use /content on Colab, otherwise ~/.cache/ordcon."""
    if Path("/content").is_dir():
        return Path("/content/shape_predictor_68_face_landmarks.dat")
    return Path.home() / ".cache" / "ordcon" / "shape_predictor_68_face_landmarks.dat"


def default_work_dir(dataset: str) -> Path:
    """Use /content on Colab, otherwise ./work."""
    if Path("/content").is_dir():
        return Path(f"/content/processed_{dataset}")
    return Path("work") / f"processed_{dataset}"


def ensure_dlib_predictor(predictor_path: Path) -> Path:
    """Download and extract dlib's 68-point facial landmark predictor if missing."""
    predictor_path = Path(predictor_path)
    if predictor_path.exists():
        return predictor_path

    predictor_path.parent.mkdir(parents=True, exist_ok=True)
    bz2_path = predictor_path.with_suffix(predictor_path.suffix + ".bz2")
    print(f"Downloading dlib 68-landmark predictor to {bz2_path}...")
    urllib.request.urlretrieve(LANDMARK_URL, str(bz2_path))

    print("Extracting predictor...")
    with bz2.BZ2File(bz2_path, "rb") as src, open(predictor_path, "wb") as dst:
        shutil.copyfileobj(src, dst)
    bz2_path.unlink(missing_ok=True)
    return predictor_path


def _detect_largest_face(gray: np.ndarray, detector):
    """
    Fast multi-stage face detection:
      1) Fast pass at 0x upsampling.
      2) Fallback to 1x upsampling for smaller faces.
      3) Fallback with replicate border padding for tightly pre-cropped images
         (e.g., UTKFace .chip.jpg).
    Returns (rect, gray_for_predictor, pad_offset) or (None, None, 0).
    """
    rects = detector(gray, 0)
    if len(rects) > 0:
        rect = max(rects, key=lambda r: r.width() * r.height())
        return rect, gray, 0

    rects = detector(gray, 1)
    if len(rects) > 0:
        rect = max(rects, key=lambda r: r.width() * r.height())
        return rect, gray, 0

    h, w = gray.shape[:2]
    pad = max(32, int(0.25 * max(h, w)))
    padded_gray = cv2.copyMakeBorder(
        gray, pad, pad, pad, pad, borderType=cv2.BORDER_REPLICATE
    )
    rects = detector(padded_gray, 1)
    if len(rects) > 0:
        rect = max(rects, key=lambda r: r.width() * r.height())
        return rect, padded_gray, pad

    return None, None, 0


def align_and_crop_face(
    img_bgr: np.ndarray,
    detector,
    predictor,
    output_size: int = 128,
    desired_left_eye: tuple[float, float] = (0.35, 0.35),
) -> np.ndarray | None:
    """
    Detect 68 landmarks, align by eye centers, crop, and resize to output_size.
    Returns None if no face is detected.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    rect, det_gray, pad = _detect_largest_face(gray, detector)
    if rect is None:
        return None

    shape = predictor(det_gray, rect)

    # dlib 68-point indices: subject's right eye (36-41, viewer's left),
    # subject's left eye (42-47, viewer's right). Subtract pad to map back
    # onto original img_bgr coordinates.
    right_eye_pts = np.array(
        [(shape.part(i).x - pad, shape.part(i).y - pad) for i in range(36, 42)],
        dtype=np.float64,
    )
    left_eye_pts = np.array(
        [(shape.part(i).x - pad, shape.part(i).y - pad) for i in range(42, 48)],
        dtype=np.float64,
    )

    right_eye_center = right_eye_pts.mean(axis=0)
    left_eye_center = left_eye_pts.mean(axis=0)

    # Compute rotation angle and scale
    dy = left_eye_center[1] - right_eye_center[1]
    dx = left_eye_center[0] - right_eye_center[0]
    angle = np.degrees(np.arctan2(dy, dx))

    desired_right_eye_x = 1.0 - desired_left_eye[0]
    dist = float(np.hypot(dx, dy))
    if dist < 1e-6:
        return None

    desired_dist = (desired_right_eye_x - desired_left_eye[0]) * output_size
    scale = desired_dist / dist

    eyes_center = (
        float((right_eye_center[0] + left_eye_center[0]) / 2.0),
        float((right_eye_center[1] + left_eye_center[1]) / 2.0),
    )

    M = cv2.getRotationMatrix2D(eyes_center, angle, scale)
    tx = output_size * 0.5
    ty = output_size * desired_left_eye[1]
    M[0, 2] += tx - eyes_center[0]
    M[1, 2] += ty - eyes_center[1]

    aligned = cv2.warpAffine(
        img_bgr,
        M,
        (output_size, output_size),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return aligned


def _iter_images(raw_dir: Path):
    """Yield sorted image files with case-insensitive extension matching."""
    for p in sorted(raw_dir.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            yield p


def parse_agedb(raw_dir: Path) -> list[dict]:
    """Parse AgeDB filenames: {id}_{name}_{age}_{gender}.jpg"""
    records = []
    for p in _iter_images(raw_dir):
        parts = p.stem.split("_")
        if len(parts) < 4:
            continue
        try:
            age = int(parts[-2])
            if not (0 <= age <= 120):
                continue
            identity = "_".join(parts[1:-2]).strip()
            if not identity:
                continue
            records.append({"src_path": str(p), "age": age, "identity": identity})
        except ValueError:
            continue
    return records


def parse_fgnet(raw_dir: Path) -> list[dict]:
    """Parse FG-NET filenames: {subject_id}A{age}{optional_letter}.JPG"""
    records = []
    pattern = re.compile(r"^(\d+)[Aa](\d+)")
    for p in _iter_images(raw_dir):
        match = pattern.match(p.stem)
        if not match:
            continue
        identity = f"fgnet_{int(match.group(1)):03d}"
        age = int(match.group(2))
        if not (0 <= age <= 120):
            continue
        records.append({"src_path": str(p), "age": age, "identity": identity})
    return records


def parse_utkface(raw_dir: Path) -> list[dict]:
    """Parse UTKFace filenames: {age}_{gender}_{race}_{timestamp}.jpg (no IDs)."""
    records = []
    for idx, p in enumerate(_iter_images(raw_dir)):
        parts = p.stem.split("_")
        try:
            age = int(parts[0])
            if not (0 <= age <= 120):
                continue
            records.append({"src_path": str(p), "age": age, "identity": f"utk_{idx}"})
        except ValueError:
            continue
    return records


def assign_disjoint_splits(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Assign 80/10/10 train/val/test splits with zero identity overlap."""
    df = df.copy()
    df["split"] = "train"

    n_groups = df["identity"].nunique()
    if n_groups < 3:
        print(
            f"Warning: only {n_groups} unique identities found; "
            "assigning all samples to 'train'."
        )
        return df

    gss_test = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    _, temp_idx = next(gss_test.split(df, groups=df["identity"]))

    temp_df = df.iloc[temp_idx]
    if temp_df["identity"].nunique() >= 2:
        gss_val = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
        val_rel_idx, test_rel_idx = next(
            gss_val.split(temp_df, groups=temp_df["identity"])
        )
        df.iloc[temp_idx[val_rel_idx], df.columns.get_loc("split")] = "val"
        df.iloc[temp_idx[test_rel_idx], df.columns.get_loc("split")] = "test"
    else:
        df.iloc[temp_idx, df.columns.get_loc("split")] = "test"

    return df


def _init_worker(predictor_path: str):
    """Initialize dlib detector and predictor once per worker process."""
    global _WORKER_DETECTOR, _WORKER_PREDICTOR
    _WORKER_DETECTOR = dlib.get_frontal_face_detector()
    _WORKER_PREDICTOR = dlib.shape_predictor(predictor_path)


def _process_single_record(task: tuple) -> dict:
    """Read, align (or fallback), and write one image. Returns status + row dict."""
    idx, rec, work_dir_str, img_size, drop_unaligned = task
    img = cv2.imread(rec["src_path"])
    if img is None:
        return {"status": "unreadable"}

    aligned = align_and_crop_face(
        img, _WORKER_DETECTOR, _WORKER_PREDICTOR, output_size=img_size
    )
    aligned_ok = aligned is not None

    if not aligned_ok:
        if drop_unaligned:
            return {"status": "dropped_unaligned"}
        aligned = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_CUBIC)

    rel_filename = f"images/{idx:06d}.jpg"
    out_path = Path(work_dir_str) / rel_filename
    ok = cv2.imwrite(str(out_path), aligned, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    if not ok:
        return {"status": "unreadable"}

    return {
        "status": "aligned" if aligned_ok else "fallback",
        "row": {
            "filepath": rel_filename,
            "age": rec["age"],
            "identity": rec["identity"],
            "age_group_6yr": rec["age"] // 6,  # Optimal 6-year span (OrdCon Table X)
            "aligned": aligned_ok,
        },
    }


def main():
    parser = argparse.ArgumentParser(
        description="Prepare and pack facial datasets for OrdCon."
    )
    parser.add_argument(
        "--dataset", required=True, choices=["agedb", "fgnet", "utkface"]
    )
    parser.add_argument("--raw_dir", required=True, type=str)
    parser.add_argument(
        "--out_dir",
        required=True,
        type=str,
        help="Destination folder for the packed .tar archive (e.g. Google Drive)",
    )
    parser.add_argument("--img_size", type=int, default=128)
    parser.add_argument(
        "--work_dir",
        type=str,
        default=None,
        help="Local staging directory (defaults to /content/processed_<dataset> on Colab)",
    )
    parser.add_argument(
        "--predictor_path",
        type=str,
        default=None,
        help="Path to dlib 68-landmark predictor .dat file",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=max(1, min(4, os.cpu_count() or 1)),
        help="Number of parallel CPU worker processes (default: up to 4)",
    )
    parser.add_argument(
        "--drop_unaligned",
        action="store_true",
        help="Drop images where dlib fails to detect a face instead of center-resizing",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for identity-disjoint train/val/test split",
    )
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    parsers = {
        "agedb": parse_agedb,
        "fgnet": parse_fgnet,
        "utkface": parse_utkface,
    }
    records = parsers[args.dataset](raw_dir)
    print(f"[{args.dataset}] Found {len(records)} raw images in {raw_dir}.")
    if not records:
        raise RuntimeError(
            f"No valid images found for dataset '{args.dataset}' in {raw_dir}."
        )

    predictor_path = ensure_dlib_predictor(
        Path(args.predictor_path) if args.predictor_path else default_predictor_path()
    )

    work_dir = Path(args.work_dir) if args.work_dir else default_work_dir(args.dataset)
    img_out_dir = work_dir / "images"
    # Clear stale output from previous runs so old images are never packed
    if img_out_dir.exists():
        shutil.rmtree(img_out_dir)
    img_out_dir.mkdir(parents=True, exist_ok=True)

    tasks = [
        (idx, rec, str(work_dir), args.img_size, args.drop_unaligned)
        for idx, rec in enumerate(records)
    ]

    valid_rows = []
    counts = {"aligned": 0, "fallback": 0, "dropped_unaligned": 0, "unreadable": 0}

    if args.num_workers <= 1:
        _init_worker(str(predictor_path))
        for task in tqdm(tasks, desc=f"Aligning {args.dataset}"):
            res = _process_single_record(task)
            counts[res["status"]] += 1
            if "row" in res:
                valid_rows.append(res["row"])
    else:
        with ProcessPoolExecutor(
            max_workers=args.num_workers,
            initializer=_init_worker,
            initargs=(str(predictor_path),),
        ) as executor:
            for res in tqdm(
                executor.map(_process_single_record, tasks, chunksize=16),
                total=len(tasks),
                desc=f"Aligning {args.dataset} ({args.num_workers} workers)",
            ):
                counts[res["status"]] += 1
                if "row" in res:
                    valid_rows.append(res["row"])

    if not valid_rows:
        raise RuntimeError("No valid images were produced after preprocessing.")

    # Preserve deterministic order matching input records
    df = pd.DataFrame(valid_rows)
    df = assign_disjoint_splits(df, seed=args.seed)
    csv_path = work_dir / "metadata.csv"
    df.to_csv(csv_path, index=False)

    tar_name = f"{args.dataset}_{args.img_size}x{args.img_size}.tar"
    local_tar_path = work_dir / tar_name
    final_tar_path = out_dir / tar_name

    print(
        f"[{args.dataset}] Summary: total_saved={len(df)} "
        f"(aligned={counts['aligned']}, fallback_resized={counts['fallback']}, "
        f"dropped_unaligned={counts['dropped_unaligned']}, unreadable={counts['unreadable']})"
    )
    print(f"Packing archive locally to {local_tar_path}...")
    with tarfile.open(local_tar_path, "w") as tar:
        tar.add(csv_path, arcname="metadata.csv")
        tar.add(img_out_dir, arcname="images")

    if local_tar_path.resolve() != final_tar_path.resolve():
        print(f"Copying archive to {final_tar_path}...")
        shutil.copy2(local_tar_path, final_tar_path)
        local_tar_path.unlink(missing_ok=True)

    print(f"Done! Archive saved to: {final_tar_path}")


if __name__ == "__main__":
    main()
