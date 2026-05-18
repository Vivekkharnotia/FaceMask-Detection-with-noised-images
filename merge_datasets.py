import argparse
import shutil
from pathlib import Path


DEFAULT_INPUT_DATASETS = ["data", "blur_dataset"]
DEFAULT_OUTPUT_DATASET = "merged_dataset"
SPLITS = ["train", "test"]
CLASSES = ["with_mask", "without_mask"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def unique_output_path(output_dir: Path, prefix: str, source_path: Path) -> Path:
    candidate = output_dir / f"{prefix}_{source_path.name}"
    if not candidate.exists():
        return candidate

    stem = source_path.stem
    suffix = source_path.suffix
    counter = 1
    while True:
        candidate = output_dir / f"{prefix}_{stem}_{counter}{suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


def merge_dataset(input_dirs: list[Path], output_dir: Path, overwrite: bool) -> None:
    if output_dir.exists() and overwrite:
        shutil.rmtree(output_dir)

    copied = 0
    for split in SPLITS:
        for class_name in CLASSES:
            target_dir = output_dir / split / class_name
            target_dir.mkdir(parents=True, exist_ok=True)

            for input_dir in input_dirs:
                source_dir = input_dir / split / class_name
                if not source_dir.exists():
                    print(f"Skipping missing folder: {source_dir}")
                    continue

                prefix = input_dir.name
                for source_path in source_dir.iterdir():
                    if not source_path.is_file() or source_path.suffix.lower() not in IMAGE_EXTENSIONS:
                        continue

                    target_path = unique_output_path(target_dir, prefix, source_path)
                    shutil.copy2(source_path, target_path)
                    copied += 1

            count = sum(1 for path in target_dir.iterdir() if path.is_file())
            print(f"{split}/{class_name}: {count} images")

    print(f"\nMerged {copied} images into: {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge clean and blurred face-mask datasets.")
    parser.add_argument("--inputs", nargs="+", default=DEFAULT_INPUT_DATASETS)
    parser.add_argument("--output", default=DEFAULT_OUTPUT_DATASET)
    parser.add_argument("--overwrite", action="store_true", help="Delete and rebuild the output dataset.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    merge_dataset(
        input_dirs=[Path(input_dir) for input_dir in args.inputs],
        output_dir=Path(args.output),
        overwrite=args.overwrite,
    )
