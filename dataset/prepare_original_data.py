#!/usr/bin/env python3
"""
Normalize raw original recordings into label folders with metadata.
"""

import csv
import json
import re
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf

SCRIPT_DIR = Path(__file__).resolve().parent
AUDIO_EXTENSIONS = {".wav", ".mp3"}
MANIFEST_COLUMNS = [
    "filename",
    "relative_path",
    "label",
    "class_id",
    "source_type",
    "speaker_id",
    "original_id",
    "source_path",
    "sample_rate",
]


def resolve_path(path_value, base_dir):
    path = Path(path_value)
    return path if path.is_absolute() else base_dir / path


def safe_token(value):
    token = re.sub(r"[^a-zA-Z0-9]+", "_", str(value).strip().lower())
    return token.strip("_") or "unknown"


def class_id_for_label(label):
    if label == "wake":
        return 1
    if label == "non_wake":
        return 0
    raise ValueError(f"Unsupported label: {label}")


def read_audio(path, sample_rate):
    audio, sr = sf.read(path)
    if len(audio.shape) > 1:
        audio = np.mean(audio, axis=1)
    if sr != sample_rate:
        from scipy import signal

        audio = signal.resample(audio, int(len(audio) * sample_rate / sr))
    audio = np.asarray(audio, dtype=np.float32)
    audio = np.nan_to_num(audio)
    return np.clip(audio, -1.0, 1.0)


def audio_files_in_folder(folder):
    return sorted(
        file
        for file in Path(folder).iterdir()
        if file.is_file() and file.suffix.lower() in AUDIO_EXTENSIONS
    )


def collect_sources(sources, base_dir):
    items = []
    for source in sources:
        source_path = resolve_path(source["path"], base_dir)
        if not source_path.exists():
            print(f"Warning: Source path not found: {source_path}")
            continue

        label = source["label"]
        source_type = source["source_type"]
        class_id = class_id_for_label(label)

        if source.get("speaker_from_subfolder", False):
            speaker_dirs = sorted(path for path in source_path.iterdir() if path.is_dir())
            for speaker_dir in speaker_dirs:
                for audio_file in audio_files_in_folder(speaker_dir):
                    items.append(
                        {
                            "source_path": audio_file,
                            "label": label,
                            "class_id": class_id,
                            "source_type": source_type,
                            "speaker_id": safe_token(speaker_dir.name),
                        }
                    )
        else:
            speaker_id = safe_token(source.get("speaker_id", "unknown"))
            for audio_file in audio_files_in_folder(source_path):
                items.append(
                    {
                        "source_path": audio_file,
                        "label": label,
                        "class_id": class_id,
                        "source_type": source_type,
                        "speaker_id": speaker_id,
                    }
                )
    return items


def prepare_original_data(config_path):
    config_path = Path(config_path).resolve()
    base_dir = config_path.parent
    with open(config_path) as f:
        config = json.load(f)

    output_dir = resolve_path(config["output"]["output_dir"], base_dir)
    sample_rate = config["audio"].get("sample_rate", 16000)
    if config["output"].get("clean_output", True) and output_dir.exists():
        shutil.rmtree(output_dir)
    (output_dir / "wake").mkdir(parents=True, exist_ok=True)
    (output_dir / "non_wake").mkdir(parents=True, exist_ok=True)

    items = collect_sources(config["sources"], base_dir)
    counters = {}
    rows = []

    for item in items:
        label = item["label"]
        source_type = safe_token(item["source_type"])
        speaker_id = safe_token(item["speaker_id"])
        key = (label, source_type, speaker_id)
        counters[key] = counters.get(key, 0) + 1
        original_id = f"{safe_token(label)}_{source_type}_{speaker_id}_{counters[key]:03d}"
        filename = f"{original_id}.wav"
        relative_path = f"{label}/{filename}"
        audio = read_audio(item["source_path"], sample_rate)
        sf.write(output_dir / relative_path, audio, sample_rate)
        rows.append(
            {
                "filename": filename,
                "relative_path": relative_path,
                "label": label,
                "class_id": item["class_id"],
                "source_type": item["source_type"],
                "speaker_id": speaker_id,
                "original_id": original_id,
                "source_path": str(item["source_path"]),
                "sample_rate": sample_rate,
            }
        )

    manifest_path = output_dir / "manifest.csv"
    with open(manifest_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Prepared {len(rows)} normalized originals at {output_dir}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    prepare_original_data(SCRIPT_DIR / "prepare_original_data_config.json")
