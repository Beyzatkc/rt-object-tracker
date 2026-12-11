from __future__ import annotations

from pathlib import Path

DEFAULT_DATASET_DIR = Path("/home/emrullah/Projects/ImageProcessing/datasets/uav_bird_merged")
DEFAULT_SPLITS = ("train", "val", "test")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_split_stats(
        dataset_dir: Path,
        splits: tuple[str, ...] = DEFAULT_SPLITS,
) -> dict[str, dict[str, int]]:
    split_stats: dict[str, dict[str, int]] = {}

    for split in splits:
        images_dir = dataset_dir / split / "images"
        labels_dir = dataset_dir / split / "labels"

        image_files = (
            [
                p for p in images_dir.iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            ]
            if images_dir.exists()
            else []
        )

        label_stems = (
            {p.stem for p in labels_dir.glob("*.txt") if p.is_file()}
            if labels_dir.exists()
            else set()
        )

        image_stems = {p.stem for p in image_files}

        split_stats[split] = {
            "images": len(image_files),
            "labels": len(label_stems),
            "missing_labels": len(image_stems - label_stems),
            "orphan_labels": len(label_stems - image_stems),
        }

    return split_stats


def print_split_report(dataset_dir: Path, split_stats: dict[str, dict[str, int]]) -> None:
    total_images = sum(stats["images"] for stats in split_stats.values())
    total_labels = sum(stats["labels"] for stats in split_stats.values())
    total_missing = sum(stats["missing_labels"] for stats in split_stats.values())
    total_orphan = sum(stats["orphan_labels"] for stats in split_stats.values())

    print(f"Veri Seti Bölünme Raporu: {dataset_dir}")
    print(f"{'Split':<6} {'Images':>8} {'Share':>8} {'Labels':>8} {'NoLabel':>8} {'OrphanLbl':>10}")
    print("-" * 54)

    for split, stats in split_stats.items():
        share = (stats["images"] / total_images * 100.0) if total_images else 0.0
        print(
            f"{split:<6} {stats['images']:>8} {share:>7.2f}% "
            f"{stats['labels']:>8} {stats['missing_labels']:>8} {stats['orphan_labels']:>10}"
        )

    print("-" * 54)
    print(
        f"{'TOTAL':<6} {total_images:>8} {'100.00%':>8} "
        f"{total_labels:>8} {total_missing:>8} {total_orphan:>10}"
    )


def main() -> None:
    stats = collect_split_stats(DEFAULT_DATASET_DIR)
    print_split_report(DEFAULT_DATASET_DIR, stats)


if __name__ == "__main__":
    main()