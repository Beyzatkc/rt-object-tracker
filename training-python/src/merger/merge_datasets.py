import argparse
import shutil
from pathlib import Path


def remap_label_file(src_label: Path, dst_label: Path, new_class_id: int) -> int:
    if not src_label.exists():
        dst_label.write_text("", encoding="utf-8")
        return 0

    lines = src_label.read_text(encoding="utf-8").splitlines()
    updated_lines = []
    for line in lines:
        parts = line.strip().split()
        if len(parts) >= 5:
            parts[0] = str(new_class_id)
            updated_lines.append(" ".join(parts))

    dst_label.write_text("\n".join(updated_lines) + ("\n" if updated_lines else ""), encoding="utf-8")
    return len(updated_lines)


def copy_split(
        source_root: Path,
        source_split: str,
        target_root: Path,
        target_split: str,
        prefix: str,
        class_id: int,
) -> tuple[int, int]:
    img_dir = source_root / source_split / "images"
    lbl_dir = source_root / source_split / "labels"

    out_img_dir = target_root / target_split / "images"
    out_lbl_dir = target_root / target_split / "labels"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    if not img_dir.exists():
        return 0, 0

    img_count = 0
    box_count = 0
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    for img_path in sorted(img_dir.iterdir()):
        if not img_path.is_file() or img_path.suffix.lower() not in exts:
            continue

        new_stem = f"{prefix}_{img_path.stem}"
        dst_img = out_img_dir / f"{new_stem}{img_path.suffix.lower()}"
        dst_lbl = out_lbl_dir / f"{new_stem}.txt"
        src_lbl = lbl_dir / f"{img_path.stem}.txt"

        shutil.copy2(img_path, dst_img)
        box_count += remap_label_file(src_lbl, dst_lbl, class_id)
        img_count += 1

    return img_count, box_count


def write_data_yaml(target_root: Path) -> None:
    yaml_content = (
        f"path: {target_root.resolve()}\n"
        "train: train/images\n"
        "val: val/images\n"
        "test: test/images\n\n"
        "nc: 2\n"
        "names:\n"
        "  0: uav\n"
        "  1: bird\n"
    )
    (target_root / "data.yaml").write_text(yaml_content, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge UAV and Bird YOLO datasets into 0:uav, 1:bird.")
    parser.add_argument("--uav-dir", type=Path, required=True, help="Path to Anti-UAV dataset root")
    parser.add_argument("--bird-dir", type=Path, required=True, help="Path to flying bird dataset root")
    parser.add_argument("--out-dir", type=Path, default=Path("datasets/uav_bird_merged"), help="Output dataset dir")
    args = parser.parse_args()

    split_map = [("train", "train"), ("valid", "val"), ("test", "test")]
    print("=== Dataset Merge Summary ===")
    for src_split, dst_split in split_map:
        u_imgs, u_boxes = copy_split(args.uav_dir, src_split, args.out_dir, dst_split, "uav", 0)
        b_imgs, b_boxes = copy_split(args.bird_dir, src_split, args.out_dir, dst_split, "bird", 1)
        print(
            f"[{dst_split}] UAV: {u_imgs} imgs ({u_boxes} boxes) | "
            f"Bird: {b_imgs} imgs ({b_boxes} boxes) | "
            f"Total: {u_imgs + b_imgs} imgs"
        )

    write_data_yaml(args.out_dir)
    print(f"Saved merged dataset to: {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()