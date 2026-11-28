"""Dung manifest + nhan GT cho VisA-PCB (subset pcb1..pcb4).

Vi sao co script nay: pipeline (main.py, experiments/*.py) chi doc du lieu qua
`pairs_manifest.csv` + `labels/<pair_id>.txt`. VisA la bo anomaly detection
(ECCV 2022) khong co san cap template-test, nen phai sinh ra:

    1 anh Normal  -> template (bo sach, dung lam mau)
    N anh Anomaly -> test
    Masks/Anomaly -> connected components -> bbox -> labels/<pair_id>.txt

Nhan GT ghi theo toa do ANH TEST (giong PKU), don vi pixel, dinh dang
"x y w h class_id" de `evaluation.read_labels` doc duoc. Khi do, GT phai duoc
chieu qua H truoc khi so voi bbox phat hien (dung `evaluation.project_boxes`,
nhu D1).

Vi du:
    python experiments/build_visa_manifest.py --limit 5      # thu 5 cap/subset
    python experiments/build_visa_manifest.py                # full 4 subset
    python experiments/build_visa_manifest.py --template pcb1=pcb1/Data/Images/Normal/010.JPG
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR.parent))

SUBSETS = ("pcb1", "pcb2", "pcb3", "pcb4")
MANIFEST_FIELDS = ["pair_id", "class_name", "class_id", "board_id", "kind",
                   "test_path", "template_path", "annotation_path", "label_path",
                   "num_objects", "width", "height"]
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def find_root(base: Path) -> Path:
    """Tim thu muc goc VisA (thuong la `VisA_20220922/` sau khi giai nen)."""
    for candidate in (base / "VisA_20220922", base):
        if candidate.is_dir() and any((candidate / s).is_dir() for s in SUBSETS):
            return candidate
    hits = [p.parent.parent for p in base.rglob("Data")]
    for hit in hits:
        if hit.name.lower() in SUBSETS:
            return hit.parent
    raise SystemExit(f"[LOI] Khong thay VisA (Data/Images/Normal) trong '{base}'.")


def list_images(folder: Path) -> List[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir()
                  if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def mask_to_boxes(mask_path: Path, min_area: int, max_boxes: int = 0
                  ) -> Tuple[List[Tuple[int, int, int, int]], int, int]:
    """Mask -> bbox tung thanh phan. Tra (boxes, tong dien tich mask, so thanh phan)."""
    data = np.fromfile(str(mask_path), dtype=np.uint8)
    mask = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return [], 0, 0
    # Mask VisA luu gia tri 0/1 (khong phai 0/255) -> nguong > 0.
    binary = (mask > 0).astype(np.uint8)
    total = int(binary.sum())
    n, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    boxes: List[Tuple[int, int, int, int]] = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i, :5])
        if area < min_area:
            continue
        boxes.append((x, y, w, h))
    boxes.sort(key=lambda b: (b[1], b[0]))
    if max_boxes and len(boxes) > max_boxes:
        boxes = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)[:max_boxes]
        boxes.sort(key=lambda b: (b[1], b[0]))
    return boxes, total, n - 1


def rel_path(path: Path, base: Path) -> str:
    """Duong dan tuong doi so voi `base`; ngoai `base` thi giu duong dan tuyet doi."""
    path = Path(path).resolve()
    try:
        return path.relative_to(base).as_posix()
    except ValueError:
        return path.as_posix()


def parse_templates(items: Optional[Sequence[str]]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"[LOI] --template phai co dang subset=duong_dan, nhan '{item}'.")
        subset, rel = item.split("=", 1)
        out[subset.strip()] = rel.strip()
    return out


def pick_template(subset_dir: Path, index: int, root: Path,
                  override: Optional[str]) -> Path:
    if override:
        path = Path(override)
        path = path if path.is_absolute() else root / path
        if not path.is_file():
            raise SystemExit(f"[LOI] Khong thay template '{path}'.")
        return path
    normals = list_images(subset_dir / "Data" / "Images" / "Normal")
    if not normals:
        raise SystemExit(f"[LOI] '{subset_dir}' khong co Data/Images/Normal.")
    if index >= len(normals):
        raise SystemExit(f"[LOI] --template-index {index} vuot qua {len(normals)} anh Normal.")
    return normals[index]


def image_size(path: Path) -> Tuple[Optional[int], Optional[int]]:
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None, None
    h, w = image.shape[:2]
    return w, h


def build(args: argparse.Namespace) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], List[str]]:
    root = find_root(args.visa_dir)
    out_dir = args.out_dir.resolve()
    labels_dir = out_dir / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    overrides = parse_templates(args.template)

    manifest: List[Dict[str, object]] = []
    stats_rows: List[Dict[str, object]] = []
    skipped: List[str] = []

    for class_id, subset in enumerate(args.subsets, start=1):
        subset_dir = root / subset
        if not subset_dir.is_dir():
            print(f"[BO QUA] khong co subset '{subset}'.")
            continue
        template = pick_template(subset_dir, args.template_index, root, overrides.get(subset))
        anomalies = list_images(subset_dir / "Data" / "Images" / "Anomaly")
        masks_dir = subset_dir / "Data" / "Masks" / "Anomaly"
        if args.limit:
            anomalies = anomalies[:args.limit]

        n_pairs = n_gt = n_skip = 0
        areas: List[int] = []
        for test_path in anomalies:
            mask_path = masks_dir / f"{test_path.stem}.png"
            if not mask_path.is_file():
                skipped.append(f"{subset}/{test_path.name}: khong co mask")
                n_skip += 1
                continue
            boxes, mask_area, n_comp = mask_to_boxes(mask_path, args.min_comp_area,
                                                     args.max_boxes)
            if not boxes:
                skipped.append(f"{subset}/{test_path.name}: mask rong sau loc "
                               f"({n_comp} thanh phan, {mask_area} px)")
                n_skip += 1
                continue

            pair_id = f"{subset}_{test_path.stem}"
            label_path = labels_dir / f"{pair_id}.txt"
            label_path.write_text(
                "".join(f"{x} {y} {w} {h} {class_id}\n" for x, y, w, h in boxes),
                encoding="utf-8")

            width, height = image_size(test_path)
            manifest.append({
                "pair_id": pair_id,
                "class_name": subset,
                "class_id": class_id,
                "board_id": subset,
                "kind": "visa",
                "test_path": rel_path(test_path, out_dir),
                "template_path": rel_path(template, out_dir),
                "annotation_path": rel_path(mask_path, out_dir),
                "label_path": rel_path(label_path, out_dir),
                "num_objects": len(boxes),
                "width": width or "",
                "height": height or "",
            })
            n_pairs += 1
            n_gt += len(boxes)
            areas.extend(w * h for _, _, w, h in boxes)
            stats_rows.append({
                "pair_id": pair_id, "subset": subset, "template": template.name,
                "n_objects": len(boxes), "mask_area_px": mask_area,
                "mask_components": n_comp,
                "gt_area_min_px": min(w * h for _, _, w, h in boxes),
                "gt_area_med_px": int(np.median([w * h for _, _, w, h in boxes])),
                "gt_area_max_px": max(w * h for _, _, w, h in boxes),
            })

        print(f"  {subset:5s} template={template.name:12s} cap={n_pairs:4d} GT={n_gt:4d} "
              f"bo_qua={n_skip:3d} GT_box_median={int(np.median(areas)) if areas else 0} px")

    return manifest, stats_rows, skipped


def write_csv(rows: List[Dict[str, object]], path: Path, fields: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sinh manifest + labels cho VisA-PCB.")
    p.add_argument("--visa-dir", type=Path, default=Path("data/VisA"))
    p.add_argument("--out-dir", type=Path, default=Path("data/VisA"))
    p.add_argument("--subsets", nargs="+", default=list(SUBSETS))
    p.add_argument("--template-index", type=int, default=0,
                   help="Chon anh Normal thu may lam template (0 = dau tien).")
    p.add_argument("--template", nargs="*", default=None, metavar="SUBSET=PATH",
                   help="Ghi de template, vd pcb1=pcb1/Data/Images/Normal/010.JPG")
    p.add_argument("--min-comp-area", type=int, default=16,
                   help="Bo thanh phan mask nho hon N px (nhieu/ria mask).")
    p.add_argument("--max-boxes", type=int, default=0,
                   help="Giu toi da N box lon nhat moi anh (0 = giu het).")
    p.add_argument("--limit", type=int, default=0, help="Chi lay N anh Anomaly/subset.")
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    print(f"VisA: {args.visa_dir.resolve()} -> manifest {args.out_dir.resolve()}")
    manifest, stats_rows, skipped = build(args)

    out_dir = args.out_dir.resolve()
    write_csv(manifest, out_dir / "pairs_manifest.csv", MANIFEST_FIELDS)
    write_csv(stats_rows, out_dir / "visa_gt_stats.csv",
              ["pair_id", "subset", "template", "n_objects", "mask_area_px",
               "mask_components", "gt_area_min_px", "gt_area_med_px", "gt_area_max_px"])

    n_gt = sum(int(r["num_objects"]) for r in manifest)
    print(f"\nTong: {len(manifest)} cap, {n_gt} GT -> {out_dir / 'pairs_manifest.csv'}")
    if skipped:
        print(f"Bo qua {len(skipped)} cap:")
        for line in skipped[:10]:
            print(f"  - {line}")
        if len(skipped) > 10:
            print(f"  ... va {len(skipped) - 10} cap khac")
    if not manifest:
        raise SystemExit("[LOI] Manifest rong - kiem tra lai duong dan VisA.")


if __name__ == "__main__":
    main()
