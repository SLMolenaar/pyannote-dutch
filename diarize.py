"""Who speaks when in a recording, with one of the Dutch models. Prints one line per turn."""

import argparse
from pathlib import Path

from der import load_pipeline

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--model", default="model-nemotron", choices=["model", "model-nemotron"])
    parser.add_argument("--num-speakers", type=int)
    parser.add_argument("--rttm", type=Path, help="also write the result to this file")
    args = parser.parse_args()

    # only the second model was tested without the constraint
    pipeline = load_pipeline(str(Path(__file__).parent / args.model), constrained=args.model != "model-nemotron")
    diarization = pipeline(args.audio, num_speakers=args.num_speakers).speaker_diarization
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        print(f"{turn.start:8.1f} {turn.end:8.1f}  {speaker}")
    if args.rttm:
        with open(args.rttm, "w") as f:
            diarization.write_rttm(f)
