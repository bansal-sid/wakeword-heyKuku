import numpy as np
import soundfile as sf
import openwakeword
from openwakeword.model import Model

# ─────────────────────────────────────────────
# CONFIGURATION — edit these to match your setup
# ─────────────────────────────────────────────
MODEL_PATH      = "hey_kuku.onnx"       # Path to your ONNX model file
AUDIO_PATH      = "dataset/train/wake/original/sample_6.wav"   # Path to a 16kHz mono WAV file for testing
AUDIO_PATH      = "dataset/dataset_split/test/negative/sample_1_aug_014_similar.wav"   # Path to a 16kHz mono WAV file for testing
THRESHOLD       = 0.5                # Detection confidence threshold (0.0 - 1.0)
FRAME_SIZE      = 1280               # 80ms frame at 16kHz (16000 * 0.08 = 1280 samples)


def load_audio_frames(audio_path: str, frame_size: int) -> list:
    """
    Load a WAV file and split it into fixed-size frames.
    Audio must be 16kHz mono 16-bit PCM.
    """
    audio, sample_rate = sf.read(audio_path, dtype="int16")

    if sample_rate != 16000:
        raise ValueError(f"Expected 16kHz audio, got {sample_rate}Hz. Please resample first.")

    if audio.ndim > 1:
        audio = audio[:, 0]  # Take left channel if stereo

    # Split into frames
    frames = []
    for start in range(0, len(audio) - frame_size + 1, frame_size):
        frames.append(audio[start : start + frame_size])

    return frames


def main():
    # ── 1. Download required openwakeword resource models (melspectrogram etc.) ──
    # This is a one-time download. Safe to call every run — skips if already present.
    print("Checking / downloading openwakeword resource models...")
    openwakeword.utils.download_models()
    print("Resource models ready.\n")

    # ── 2. Load the openwakeword model ──────────────────────────────────────
    print(f"Loading model: {MODEL_PATH}")
    model = Model(
        wakeword_models=[MODEL_PATH],
        inference_framework="onnx",     # explicitly use ONNX runtime
    )
    print("Model loaded successfully.\n")

    # ── 3. Load audio and split into frames ─────────────────────────────────
    print(f"Loading audio: {AUDIO_PATH}")
    frames = load_audio_frames(AUDIO_PATH, FRAME_SIZE)
    print(f"Total frames to process: {len(frames)}\n")

    # ── 4. Run inference frame by frame ─────────────────────────────────────
    wake_word_detected = False

    for i, frame in enumerate(frames):
        predictions = model.predict(frame)

        for wake_word, score in predictions.items():
            timestamp_ms = i * 80  # each frame = 80ms
            print(f"[{timestamp_ms:>6}ms] {wake_word}: {score:.4f}", end="")

            if score >= THRESHOLD:
                print(f"  ✅ WAKE WORD DETECTED! (score={score:.4f} >= threshold={THRESHOLD})")
                wake_word_detected = True
            else:
                print()  # newline

    # ── 5. Summary ──────────────────────────────────────────────────────────
    print("\n" + "─" * 50)
    if wake_word_detected:
        print("Result: ✅ Wake word was detected in the audio.")
    else:
        print("Result: ❌ Wake word was NOT detected in the audio.")
    print("─" * 50)


if __name__ == "__main__":
    main()