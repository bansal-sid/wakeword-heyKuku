"""
Wake word TTS sample generator using 3 engines:
  - Coqui TTS   -> output_dir/coqui/
  - edge-tts    -> output_dir/edge/
  - piper-tts   -> output_dir/piper/

Install dependencies:
    pip install TTS edge-tts piper-tts soundfile
    # piper also needs voice model files downloaded — see piper section below

Naming convention:  {engine}_{gender}_{NNN}.wav
  - engine  : coqui / edge / piper
  - gender  : female / male / british  (per voice)
  - NNN     : 3-digit global counter that resets per engine (001, 002, ...)

Diversity strategy:
  Each engine sweeps a grid of available acoustic parameters
  (noise_scale, noise_scale_w, length_scale, rate, pitch) so every
  sample is acoustically distinct. num_files controls how many
  parameter-combo x text combinations are generated per voice/model.
"""

import asyncio
import itertools
from pathlib import Path


# ── parameter grids ───────────────────────────────────────────────────────────

LENGTH_SCALES  = [0.8, 0.9, 1.0, 1.1, 1.2, 1.3]
NOISE_SCALES   = [0.3, 0.5, 0.7, 0.9]
NOISE_SCALE_WS = [0.6, 0.8, 1.0]
EDGE_RATES     = ["-10%", "-5%", "+0%", "+5%", "+10%", "+15%", "+20%"]
EDGE_PITCHES   = ["-5Hz", "+0Hz", "+5Hz", "+10Hz"]


def _build_grid(*axes) -> list:
    return list(itertools.product(*axes))


# ── helpers ───────────────────────────────────────────────────────────────────

async def _edge_synth(text: str, voice: str, rate: str, pitch: str, out_path: str) -> None:
    import edge_tts
    communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate, pitch=pitch)
    await communicate.save(out_path)


# ── engines ───────────────────────────────────────────────────────────────────

def generate_coqui_samples(
    texts: list,
    out_dir: Path,
    num_files: int,
) -> None:
    """
    Coqui TTS.
    Models + genders:
      tacotron2  tts_models/en/ljspeech/tacotron2-DDC   female
      vits_vctk  tts_models/en/vctk/vits                male   (speaker p226)
      glow_tts   tts_models/en/ljspeech/glow-tts        female
    Counter is global across all three models within this engine.
    """
    try:
        from TTS.api import TTS
    except ImportError:
        print("[coqui] TTS not installed. Run: pip install TTS")
        return

    out_dir.mkdir(parents=True, exist_ok=True)

    # (gender_tag, model_name, speaker, supports_noise)
    models = [
        ("female", "tts_models/en/ljspeech/tacotron2-DDC", None,   False),
        ("male",   "tts_models/en/vctk/vits",              "p226", True),
        ("female", "tts_models/en/ljspeech/glow-tts",      None,   False),
    ]

    counter = 1  # global counter for this engine

    for gender_tag, model_name, speaker, supports_noise in models:
        print(f"[coqui] Loading model: {model_name}")
        tts = TTS(model_name=model_name, progress_bar=False)

        if supports_noise:
            grid = _build_grid(NOISE_SCALES, NOISE_SCALE_WS, LENGTH_SCALES)
        else:
            grid = [(ls,) for ls in LENGTH_SCALES]

        for run in range(num_files):
            params = grid[run % len(grid)]

            if supports_noise:
                noise_scale, noise_scale_w, length_scale = params
            else:
                length_scale = params[0]
                noise_scale = noise_scale_w = None

            for text in texts:
                out_path = str(out_dir / f"coqui_{gender_tag}_{counter:03d}.wav")
                kwargs = dict(text=text, file_path=out_path, length_scale=length_scale)
                if speaker:
                    kwargs["speaker"] = speaker
                if supports_noise:
                    kwargs["noise_scale"]   = noise_scale
                    kwargs["noise_scale_w"] = noise_scale_w
                tts.tts_to_file(**kwargs)
                print(f"[coqui] Saved: {out_path}")
                counter += 1


def generate_edge_samples(
    texts: list,
    out_dir: Path,
    num_files: int,
) -> None:
    """
    edge-tts.
    Voices + genders:
      en-US-AriaNeural   female
      en-US-GuyNeural    male
      en-GB-SoniaNeural  british
    Counter is global across all voices within this engine.
    """
    try:
        import edge_tts  # noqa: F401
    except ImportError:
        print("[edge] edge-tts not installed. Run: pip install edge-tts")
        return

    out_dir.mkdir(parents=True, exist_ok=True)

    voices = [
        ("female",  "en-US-AriaNeural"),
        ("male",    "en-US-GuyNeural"),
        ("british", "en-GB-SoniaNeural"),
    ]

    grid = _build_grid(EDGE_RATES, EDGE_PITCHES)
    counter = 1

    for gender_tag, voice_name in voices:
        for run in range(num_files):
            rate, pitch = grid[run % len(grid)]
            for text in texts:
                out_path = str(out_dir / f"edge_{gender_tag}_{counter:03d}.mp3")
                asyncio.run(_edge_synth(text, voice_name, rate, pitch, out_path))
                print(f"[edge] Saved: {out_path}")
                counter += 1


def generate_piper_samples(
    texts: list,
    out_dir: Path,
    num_files: int,
    piper_models_dir: Path,
) -> None:
    """
    piper-tts.
    Voices + genders:
      en_US-lessac-medium  female
      en_US-ryan-medium    male
    Counter is global across both voices within this engine.
    """
    try:
        from piper.voice import PiperVoice
    except ImportError:
        print("[piper] piper-tts not installed. Run: pip install piper-tts")
        return

    import wave

    out_dir.mkdir(parents=True, exist_ok=True)

    voice_configs = [
        ("female", piper_models_dir / "en_US-lessac-medium.onnx"),
        ("male",   piper_models_dir / "en_US-ryan-medium.onnx"),
    ]

    grid = _build_grid(NOISE_SCALES, NOISE_SCALE_WS, LENGTH_SCALES)
    counter = 1

    for gender_tag, model_path in voice_configs:
        if not model_path.exists():
            print(f"[piper] Model not found: {model_path}  -- skipping {gender_tag}")
            print("        Download from https://huggingface.co/rhasspy/piper-voices")
            continue

        print(f"[piper] Loading model: {model_path}")
        voice = PiperVoice.load(str(model_path))

        # Probe API version
        import inspect
        _sig_params = list(inspect.signature(voice.synthesize).parameters.keys())
        try:
            from piper.voice import SynthesisConfig as _SC
            _use_config = True
        except ImportError:
            _use_config = False
        _use_kwargs = (not _use_config) and any(
            p in _sig_params for p in ("noise_scale", "length_scale")
        )

        if _use_config:
            print(f"[piper/{gender_tag}] API: SynthesisConfig")
        elif _use_kwargs:
            print(f"[piper/{gender_tag}] API: direct kwargs")
        else:
            print(f"[piper/{gender_tag}] API: no params (all runs will sound identical)")

        for run in range(num_files):
            noise_scale, noise_w, length_scale = grid[run % len(grid)]
            for text in texts:
                out_path = out_dir / f"piper_{gender_tag}_{counter:03d}.wav"
                with wave.open(str(out_path), "w") as wav_file:
                    if _use_config:
                        cfg = _SC(
                            noise_scale=noise_scale,
                            noise_w_scale=noise_w,
                            length_scale=length_scale,
                        )
                        voice.synthesize(text, wav_file, synth_config=cfg)
                    elif _use_kwargs:
                        voice.synthesize(
                            text, wav_file,
                            noise_scale=noise_scale,
                            noise_w_scale=noise_w,
                            length_scale=length_scale,
                        )
                    else:
                        voice.synthesize(text, wav_file)
                print(f"[piper] Saved: {out_path}")
                counter += 1


# ── entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    # ── CONFIG — edit everything here ────────────────────────────────────────
    output_dir       = Path("./tts_output")   # root output folder
    piper_models_dir = Path("./piper_models") # folder with .onnx + .onnx.json files
    text_samples     = [                      # wake-word phrases to synthesise
        "hey kuku"
    ]
    # num_files: parameter-combo runs per voice per text.
    # Grid sizes: piper/coqui-vits = 72, coqui-taco/glow = 6, edge = 28
    num_files = 10
    # ─────────────────────────────────────────────────────────────────────────

    coqui_dir = output_dir / "coqui"
    edge_dir  = output_dir / "edge"
    piper_dir = output_dir / "piper"

    print("=" * 60)
    print(f"Output root      : {output_dir.resolve()}")
    print(f"Texts            : {text_samples}")
    print(f"Samples per voice: {num_files} x {len(text_samples)} texts")
    print("=" * 60)

    # print("\n[1/3] Coqui TTS")
    # generate_coqui_samples(text_samples, coqui_dir, num_files)

    print("\n[2/3] edge-tts")
    generate_edge_samples(text_samples, edge_dir, num_files)

    # print("\n[3/3] piper-tts")
    # generate_piper_samples(text_samples, piper_dir, num_files, piper_models_dir)

    wav_files = sorted(output_dir.rglob("*.wav"))
    mp3_files = sorted(output_dir.rglob("*.mp3"))
    print(f"\nDone.  {len(wav_files)} WAV + {len(mp3_files)} MP3 files generated.")
    print(f"   Output: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
