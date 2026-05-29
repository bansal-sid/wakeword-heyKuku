#!/usr/bin/env python3
"""
Augment already-split normalized originals into the final training dataset.
"""

import csv
import json
import os
import random
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

SCRIPT_DIR = Path(__file__).resolve().parent
DATASET_FIELDS = [
    "filename",
    "split",
    "label",
    "class_id",
    "relative_path",
    "original_path",
    "source_type",
    "speaker_id",
    "original_id",
    "augmentation_index",
    "is_original",
]

try:
    from audiomentations import (
        Compose,
        AddGaussianNoise,
        TimeStretch,
        PitchShift,
        Shift,
        Gain,
        AddBackgroundNoise,
        LowPassFilter,
        HighPassFilter,
    )
except ImportError:
    print("ERROR: audiomentations not installed")
    print("Install with: pip install audiomentations")
    exit(1)


def resolve_path(path_value, base_dir):
    path = Path(path_value)
    return path if path.is_absolute() else base_dir / path


def create_augmenter(sample_rate=16000, background_noise_dir=None):
    transforms = [
        AddGaussianNoise(min_amplitude=0.001, max_amplitude=0.01, p=0.3),
        TimeStretch(min_rate=0.92, max_rate=1.08, leave_length_unchanged=True, p=0.3),
        PitchShift(min_semitones=-1.5, max_semitones=1.5, p=0.3),
        Shift(min_shift=-0.1, max_shift=0.1, rollover=False, p=0.3),
        Gain(min_gain_db=-6, max_gain_db=3, p=0.4),
        LowPassFilter(min_cutoff_freq=3000, max_cutoff_freq=7000, p=0.1),
        HighPassFilter(min_cutoff_freq=20, max_cutoff_freq=150, p=0.1),
    ]

    if background_noise_dir and Path(background_noise_dir).exists():
        noise_files = list(Path(background_noise_dir).glob("*.wav"))
        if noise_files:
            transforms.insert(
                1,
                AddBackgroundNoise(
                    sounds_path=background_noise_dir,
                    min_snr_db=10,
                    max_snr_db=25,
                    p=0.4,
                ),
            )
            print(f"Using background noise from: {background_noise_dir}")
    return Compose(transforms)


def read_audio(path):
    audio, sr = sf.read(path)
    if len(audio.shape) > 1:
        audio = np.mean(audio, axis=1)
    return np.asarray(audio, dtype=np.float32), sr


def write_audio(path, audio, sample_rate):
    audio = np.asarray(audio, dtype=np.float32)
    audio = np.nan_to_num(audio)
    audio = np.clip(audio, -1.0, 1.0)
    sf.write(path, audio, sample_rate)


def external_negative_rows(negative_dirs, base_dir):
    rows = []
    for neg_dir in negative_dirs:
        neg_path = resolve_path(neg_dir, base_dir)
        if not neg_path.exists():
            print(f"Warning: Extra negative directory not found: {neg_path}")
            continue
        for file in sorted(neg_path.rglob("*.wav")):
            rows.append(
                {
                    "source_path": file,
                    "filename": file.name,
                    "label": "negative",
                    "class_id": 0,
                    "original_path": str(file),
                    "source_type": "external_negative",
                    "speaker_id": file.parent.name,
                    "original_id": f"external_negative_{file.parent.name}_{file.stem}",
                    "augmentation_index": "0",
                    "is_original": "true",
                }
            )
    return rows


def relative_to_output(path, output_dir):
    return Path(os.path.relpath(path, output_dir)).as_posix()


def augment_split(split_name, rows, original_data_dir, output_dir, augmenter, sample_rate, augmentations_per_file):
    csv_rows = []
    for row in rows:
        source_path = original_data_dir / row["relative_path"]
        audio, sr = read_audio(source_path)
        if sr != sample_rate:
            raise ValueError(f"Expected normalized audio at {sample_rate} Hz, got {sr}: {source_path}")

        dest_label = "positive" if int(row["class_id"]) == 1 else "negative"
        dest_dir = output_dir / "audio" / split_name / dest_label
        dest_dir.mkdir(parents=True, exist_ok=True)

        for augmentation_index in range(augmentations_per_file):
            output_audio = audio if augmentation_index == 0 else augmenter(samples=audio, sample_rate=sample_rate)
            filename = f"{row['original_id']}_aug_{augmentation_index:03d}.wav"
            relative_path = f"audio/{split_name}/{dest_label}/{filename}"
            write_audio(output_dir / relative_path, output_audio, sample_rate)
            csv_rows.append(
                {
                    "filename": filename,
                    "split": split_name,
                    "label": dest_label,
                    "class_id": row["class_id"],
                    "relative_path": relative_path,
                    "original_path": row["source_path"],
                    "source_type": row["source_type"],
                    "speaker_id": row["speaker_id"],
                    "original_id": row["original_id"],
                    "augmentation_index": augmentation_index,
                    "is_original": str(augmentation_index == 0).lower(),
                }
            )
    return csv_rows


def write_csvs(output_dir, rows):
    with open(output_dir / "dataset.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=DATASET_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    split_fields = ["filename", "label", "class_id", "relative_path", "source_type", "speaker_id", "original_id"]
    for split_name in ["train", "val", "test"]:
        split_rows = [row for row in rows if row["split"] == split_name]
        with open(output_dir / f"{split_name}.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=split_fields)
            writer.writeheader()
            for row in split_rows:
                writer.writerow({field: row[field] for field in split_fields})

    with open(output_dir / "statistics.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Split", "Positive", "Negative", "Total", "Ratio"])
        for split_name in ["train", "val", "test"]:
            split_rows = [row for row in rows if row["split"] == split_name]
            counts = Counter(row["label"] for row in split_rows)
            pos = counts["positive"]
            neg = counts["negative"]
            ratio = f"1:{neg / pos:.1f}" if pos else "N/A"
            writer.writerow([split_name, pos, neg, len(split_rows), ratio])


def augment_from_config(config_path):
    config_path = Path(config_path).resolve()
    base_dir = config_path.parent
    with open(config_path) as f:
        config = json.load(f)

    split_dir = resolve_path(config["input"]["split_dir"], base_dir)
    original_data_dir = resolve_path(config["input"]["original_data_dir"], base_dir)
    output_dir = resolve_path(config["output"]["output_dir"], base_dir)
    sample_rate = config["augmentation"].get("sample_rate", 16000)
    augmentations_per_file = config["augmentation"]["augmentations_per_file"]
    negative_ratio = config["split"]["negative_ratio"]
    random.seed(config["split"].get("seed", 42))

    if config["output"].get("clean_output", True) and output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    background_noise_dir = config["augmentation"].get("background_noise_dir")
    if background_noise_dir:
        background_noise_dir = resolve_path(background_noise_dir, base_dir)
    augmenter = create_augmenter(sample_rate, background_noise_dir)

    all_rows = []
    for split_name in ["train", "val", "test"]:
        with open(split_dir / f"{split_name}.csv", newline="") as f:
            split_rows = list(csv.DictReader(f))
        all_rows.extend(
            augment_split(
                split_name,
                split_rows,
                original_data_dir,
                output_dir,
                augmenter,
                sample_rate,
                augmentations_per_file,
            )
        )

    external_rows = external_negative_rows(config["input"].get("extra_negative_dirs", []), base_dir)
    random.shuffle(external_rows)
    for split_name in ["train", "val", "test"]:
        split_rows = [row for row in all_rows if row["split"] == split_name]
        positives = sum(1 for row in split_rows if row["label"] == "positive")
        existing_negatives = sum(1 for row in split_rows if row["label"] == "negative")
        needed = max(0, positives * negative_ratio - existing_negatives)
        selected, external_rows = external_rows[:needed], external_rows[needed:]
        for row in selected:
            row = dict(row)
            row["split"] = split_name
            row["relative_path"] = relative_to_output(row["source_path"], output_dir)
            all_rows.append(row)

    write_csvs(output_dir, all_rows)
    print(f"Generated final training dataset at {output_dir}")
    for split_name in ["train", "val", "test"]:
        rows = [row for row in all_rows if row["split"] == split_name]
        counts = Counter(row["label"] for row in rows)
        ratio = f"1:{counts['negative'] / counts['positive']:.1f}" if counts["positive"] else "N/A"
        print(f"{split_name:5s} positive={counts['positive']:5d} negative={counts['negative']:6d} total={len(rows):6d} ratio={ratio}")


if __name__ == "__main__":
    augment_from_config(SCRIPT_DIR / "augment_folders_config.json")
