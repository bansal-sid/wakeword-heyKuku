from pathlib import Path

folder = Path("./train/similar_negatives/original")
wav_files = sorted(folder.glob("*.wav"))

# Phase 1: rename to temporary unique names
temp_files = []
for i, p in enumerate(wav_files):
    tmp = p.with_name(f".__tmp__{i}.wav")
    p.rename(tmp)
    temp_files.append(tmp)

# Phase 2: rename to final desired names
for i, p in enumerate(temp_files, start=1):
    p.rename(p.with_name(f"sample_{i}.wav"))
