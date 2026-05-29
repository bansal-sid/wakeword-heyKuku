import subprocess
from pathlib import Path


def convert_ogg_to_wav(input_root: str, output_root: str):
    input_root = Path(input_root)
    output_root = Path(output_root)

    for ogg_path in input_root.rglob("*.ogg"):
        # Preserve directory structure
        relative_path = ogg_path.relative_to(input_root)
        wav_path = (output_root / relative_path).with_suffix(".wav")

        # Create output directory if needed
        wav_path.parent.mkdir(parents=True, exist_ok=True)

        cmd = [
            "ffmpeg",
            "-y",
            "-i", str(ogg_path),
            "-ac", "1",              # mono
            "-ar", "16000",          # 16 kHz
            "-sample_fmt", "s16",    # 16-bit PCM
            str(wav_path)
        ]

        try:
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        except subprocess.CalledProcessError:
            print(f"Failed: {ogg_path}")


def main():
    # Set paths here directly
    input_dir = "./original_recordings/whatsapp"
    output_dir = "./original_recordings/converted_whatsapp"

    convert_ogg_to_wav(input_dir, output_dir)


if __name__ == "__main__":
    main()