"""Diarize one IFADV dialogue with pyannote and print the DER."""

import argparse
import os
from pathlib import Path

import soundfile
from pyannote.core import Segment, Timeline
from pyannote.database.util import load_rttm
from pyannote.metrics.diarization import DiarizationErrorRate

DATA = Path("data/ifadv")


def diarize(wav, model, num_speakers=None):
    # slow import, not needed for scoring an existing rttm
    import torch
    from pyannote.audio import Pipeline

    pipeline = Pipeline.from_pretrained(model, token=os.environ.get("HF_TOKEN"))
    if torch.cuda.is_available():
        pipeline.to(torch.device("cuda"))
    return pipeline(wav, num_speakers=num_speakers).speaker_diarization


def score(reference, hypothesis, duration):
    """No collar, overlapping speech included."""
    uem = Timeline([Segment(0, duration)])
    return DiarizationErrorRate(collar=0, skip_overlap=False)(reference, hypothesis, uem=uem, detailed=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dialogue", help="e.g. DVA13U")
    parser.add_argument("--model", default="pyannote/speaker-diarization-community-1")
    parser.add_argument("--num-speakers", type=int)
    parser.add_argument("--rttm", type=Path, help="score this file instead of running a model")
    args = parser.parse_args()

    wav = DATA / f"{args.dialogue}.wav"
    reference = load_rttm(DATA / f"{args.dialogue}.rttm")[args.dialogue]
    if args.rttm:
        hypothesis = load_rttm(args.rttm)[args.dialogue]
    else:
        hypothesis = diarize(wav, args.model, args.num_speakers)
        hypothesis.uri = args.dialogue
        out = Path("results") / args.model.split("/")[-1] / f"{args.dialogue}.rttm"
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as f:
            hypothesis.write_rttm(f)

    result = score(reference, hypothesis, soundfile.info(wav).duration)
    print(f"{args.dialogue}  DER {result['diarization error rate']:.1%}")
    for part in ("missed detection", "false alarm", "confusion"):
        print(f"  {part:<17} {result[part] / result['total']:6.1%}")
