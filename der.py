"""Diarize one IFADV dialogue with pyannote and print the DER."""

import argparse
import os
from pathlib import Path

from pyannote.database.util import load_rttm, load_uem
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


def score(reference, hypothesis, uem, margin=0):
    """Overlapping speech is included, margin is in seconds on each side of a turn boundary."""
    # pyannote.metrics takes the total width of the collar
    return DiarizationErrorRate(collar=2 * margin, skip_overlap=False)(reference, hypothesis, uem=uem, detailed=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dialogue", help="e.g. DVA13U")
    parser.add_argument("--model", default="pyannote/speaker-diarization-community-1")
    parser.add_argument("--num-speakers", type=int)
    parser.add_argument("--rttm", type=Path, help="score this file instead of running a model")
    args = parser.parse_args()

    reference = load_rttm(DATA / f"{args.dialogue}.rttm")[args.dialogue]
    uem = load_uem(DATA / f"{args.dialogue}.uem")[args.dialogue]
    if args.rttm:
        hypothesis = load_rttm(args.rttm)[args.dialogue]
    else:
        hypothesis = diarize(DATA / f"{args.dialogue}.wav", args.model, args.num_speakers)
        hypothesis.uri = args.dialogue
        out = Path("results") / args.model.split("/")[-1] / f"{args.dialogue}.rttm"
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as f:
            hypothesis.write_rttm(f)

    strict = score(reference, hypothesis, uem)
    lenient = score(reference, hypothesis, uem, margin=0.25)
    print(f"{args.dialogue:<18} strict  0.25 s margin")
    for part in ("missed detection", "false alarm", "confusion"):
        print(f"{part:<18} {strict[part] / strict['total']:6.1%}  {lenient[part] / lenient['total']:13.1%}")
    print(f"{'DER':<18} {strict['diarization error rate']:6.1%}  {lenient['diarization error rate']:13.1%}")
