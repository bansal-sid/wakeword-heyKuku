#!/usr/bin/env python3
"""
Split normalized original recordings before augmentation.
"""

import csv
import json
import random
import shutil
from collections import Counter
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
DATASET_FIELDS = [
    "filename",
    "split",
    "label",
    "class_id",
    "relative_path",
    "source_type",
    "speaker_id",
    "original_id",
    "source_path",
    "sample_rate",
]


def resolve_path(path_value, base_dir):
    path = Path(path_value)
    return path if path.is_absolute() else base_dir / path


def split_rows(rows, train_ratio, val_ratio):
    rows = list(rows)
    random.shuffle(rows)
    n_total = len(rows)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    return {
        "train": rows[:n_train],
        "val": rows[n_train:n_train + n_val],
        "test": rows[n_train + n_val:],
    }


def write_split_csvs(output_dir, rows_by_split):
    all_rows = []
    for split_name, rows in rows_by_split.items():
        for row in rows:
            out_row = dict(row)
            out_row["split"] = split_name
            all_rows.append(out_row)

    with open(output_dir / "dataset.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=DATASET_FIELDS)
        writer.writeheader()
        writer.writerows(all_rows)

    split_fields = [field for field in DATASET_FIELDS if field != "split"]
    for split_name in ["train", "val", "test"]:
        with open(output_dir / f"{split_name}.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=split_fields)
            writer.writeheader()
            for row in rows_by_split[split_name]:
                writer.writerow({field: row[field] for field in split_fields})

    with open(output_dir / "statistics.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Split", "Wake", "Non Wake", "Total"])
        for split_name in ["train", "val", "test"]:
            counts = Counter(row["label"] for row in rows_by_split[split_name])
            writer.writerow([split_name, counts["wake"], counts["non_wake"], len(rows_by_split[split_name])])


def split_originals_from_config(config_path):
    config_path = Path(config_path).resolve()
    base_dir = config_path.parent
    with open(config_path) as f:
        config = json.load(f)

    manifest_path = resolve_path(config["input"]["manifest_path"], base_dir)
    output_dir = resolve_path(config["output"]["output_dir"], base_dir)
    if config["output"].get("clean_output", True) and output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_ratio = config["split"]["train_ratio"]
    val_ratio = config["split"]["val_ratio"]
    test_ratio = config["split"]["test_ratio"]
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 0.01:
        raise ValueError("Split ratios must sum to 1.0")

    random.seed(config["split"].get("seed", 42))
    with open(manifest_path, newline="") as f:
        rows = list(csv.DictReader(f))

    if len({row["original_id"] for row in rows}) != len(rows):
        raise ValueError("original_data manifest must contain one row per original_id")

    rows_by_split = {"train": [], "val": [], "test": []}
    for label in sorted({row["label"] for row in rows}):
        label_splits = split_rows([row for row in rows if row["label"] == label], train_ratio, val_ratio)
        for split_name in ["train", "val", "test"]:
            rows_by_split[split_name].extend(label_splits[split_name])
    write_split_csvs(output_dir, rows_by_split)

    print(f"Split {len(rows)} normalized originals into {output_dir}")
    for split_name in ["train", "val", "test"]:
        counts = Counter(row["label"] for row in rows_by_split[split_name])
        print(f"{split_name:5s} wake={counts['wake']:4d} non_wake={counts['non_wake']:4d} total={len(rows_by_split[split_name]):4d}")


if __name__ == "__main__":
    split_originals_from_config(SCRIPT_DIR / "split_config.json")
