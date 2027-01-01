import csv
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
TRAIN_IMAGE_DIR = PROJECT_DIR / "data" / "train_data" / "images"
TRAIN_LABELS_PATH = PROJECT_DIR / "data" / "train_data" / "labels.csv"
TEST_IMAGE_DIR = PROJECT_DIR / "data" / "test_data" / "images"


def read_training_rows():
    with TRAIN_LABELS_PATH.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.reader(file))

    normalized_rows = []
    seen_ids = set()
    for line_number, row in enumerate(rows, start=1):
        if len(row) != 2:
            raise ValueError(f"labels.csv line {line_number} must have 2 columns")

        image_name, label_text = row
        try:
            label = int(label_text)
        except ValueError as error:
            raise ValueError(f"Invalid label on labels.csv line {line_number}") from error

        stem = Path(image_name).stem
        if "_label_" in stem:
            image_id, filename_label = stem.split("_label_", maxsplit=1)
            if not filename_label.isdigit() or int(filename_label) != label:
                raise ValueError(
                    f"Filename label and CSV label disagree on line {line_number}"
                )
        else:
            image_id = stem

        if not image_id.isdigit():
            raise ValueError(f"Invalid image ID on labels.csv line {line_number}")
        if image_id in seen_ids:
            raise ValueError(f"Duplicate training image ID: {image_id}")
        seen_ids.add(image_id)

        normalized_name = f"{image_id}.jpg"
        source_path = TRAIN_IMAGE_DIR / image_name
        target_path = TRAIN_IMAGE_DIR / normalized_name
        if not source_path.is_file() and not target_path.is_file():
            raise FileNotFoundError(f"Training image not found: {source_path}")
        if source_path != target_path and source_path.exists() and target_path.exists():
            raise FileExistsError(f"Rename would overwrite existing image: {target_path}")

        normalized_rows.append((image_name, image_id, normalized_name, str(label)))

    return normalized_rows


def validate_test_names():
    for image_path in TEST_IMAGE_DIR.glob("*.jpg"):
        if not image_path.stem.isdigit():
            raise ValueError(f"Unexpected test image name: {image_path.name}")


def write_labels(rows):
    temporary_path = TRAIN_LABELS_PATH.with_suffix(".csv.tmp")
    with temporary_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerows((image_id, label) for _, image_id, _, label in rows)
    temporary_path.replace(TRAIN_LABELS_PATH)


def main():
    rows = read_training_rows()
    validate_test_names()

    rename_rows = [
        (TRAIN_IMAGE_DIR / old_name, TRAIN_IMAGE_DIR / new_name)
        for old_name, _, new_name, _ in rows
        if old_name != new_name and (TRAIN_IMAGE_DIR / old_name).is_file()
    ]

    # Stage all source files first so a later destination cannot overwrite a source.
    staged_files = []
    for index, (source_path, target_path) in enumerate(rename_rows):
        temporary_path = TRAIN_IMAGE_DIR / f".rename-{index:08d}.tmp"
        if temporary_path.exists():
            raise FileExistsError(f"Temporary rename path already exists: {temporary_path}")
        source_path.replace(temporary_path)
        staged_files.append((temporary_path, target_path))

    for temporary_path, target_path in staged_files:
        temporary_path.replace(target_path)

    write_labels(rows)
    print(f"Training image IDs normalized: {len(rows)}")
    print(f"Renamed training images: {len(rename_rows)}")
    print("Train and test image names use the ID.jpg format.")


if __name__ == "__main__":
    main()
