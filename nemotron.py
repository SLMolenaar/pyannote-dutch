# /// script
# requires-python = ">=3.10"
# dependencies = ["librosa", "soundfile", "torch", "transformers>=5.27"]
# ///
"""Diarize a folder of wav files with Nemotron 3 Diarization, one RTTM file each."""

import argparse
from pathlib import Path

import soundfile
import torch
from transformers import AutoModelForAudioFrameClassification, AutoProcessor

MODEL = "nvidia/Nemotron-3-Diarization"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", nargs="?", type=Path, default=Path("data/ifadv"))
    parser.add_argument("out", nargs="?", type=Path, default=Path("results/nemotron-3"))
    parser.add_argument("--model", default=MODEL)
    args = parser.parse_args()

    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForAudioFrameClassification.from_pretrained(args.model).eval()

    args.out.mkdir(parents=True, exist_ok=True)
    for wav in sorted(args.audio.glob("*.wav")):
        out = args.out / f"{wav.stem}.rttm"
        if out.exists():
            continue
        audio, rate = soundfile.read(wav, dtype="float32")
        inputs = processor(audio, sampling_rate=rate)
        with torch.inference_mode():
            logits = model(**inputs).logits
        lines = []
        for turn in processor.extract_speaker_dict(logits, inputs.attention_mask)[0]:
            start, duration = turn["Start"], turn["End"] - turn["Start"]
            speaker = f"speaker_{turn['Speaker']}"
            lines.append(f"SPEAKER {wav.stem} 1 {start:.3f} {duration:.3f} <NA> <NA> {speaker} <NA> <NA>\n")
        out.write_text("".join(lines))
        print("done", wav.stem, flush=True)
