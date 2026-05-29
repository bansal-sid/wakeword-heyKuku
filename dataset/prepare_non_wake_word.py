import os
import random
import librosa
import soundfile as sf
import tensorflow_datasets as tfds
from tqdm import tqdm

# ---------------- CONFIG ----------------
OUTPUT_DIR = "train/non_wake_word"
MAX_SAMPLES = 5000
SAMPLE_RATE = 16000
CLIP_DURATION = 2.0  # seconds
WORDS_TO_EXCLUDE = ["hey", "kuku"]  # safety filter
# ----------------------------------------

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Downloading Google Speech Commands...")
dataset, info = tfds.load(
    "speech_commands",
    split="train",
    with_info=True,
    shuffle_files=True
)

all_labels = info.features["label"].names
import pdb;pdb.set_trace()
excluded_label_ids = [
    all_labels.index(word)
    for word in WORDS_TO_EXCLUDE
    if word in all_labels
]

count = 0

for sample in tqdm(dataset):
    if count >= MAX_SAMPLES:
        break

    label_id = int(sample["label"])

    # Skip any label close to wake word
    if label_id in excluded_label_ids:
        continue

    audio = sample["audio"].numpy().astype("float32")
    sr = SAMPLE_RATE

    # Ensure exact 1s length
    target_len = int(CLIP_DURATION * sr)
    if len(audio) > target_len:
        audio = audio[:target_len]
    else:
        audio = librosa.util.fix_length(audio, target_len)

    out_path = os.path.join(OUTPUT_DIR, f"non_wake_{count}.wav")
    sf.write(out_path, audio, sr)
    count += 1

print(f"Saved {count} non-wake-word samples in '{OUTPUT_DIR}'")
