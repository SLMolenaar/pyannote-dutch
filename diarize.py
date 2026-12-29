"""Who speaks when in a recording, with the Dutch model. Prints one line per turn."""

import argparse
from pathlib import Path

from der import MODEL, load_pipeline

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--num-speakers", type=int)
    parser.add_argument("--rttm", type=Path, help="also write the result to this file")
    args = parser.parse_args()

    pipeline = load_pipeline(MODEL, Path("model/segmentation.pt"))
    diarization = pipeline(args.audio, num_speakers=args.num_speakers).speaker_diarization
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        print(f"{turn.start:8.1f} {turn.end:8.1f}  {speaker}")
    if args.rttm:
        with open(args.rttm, "w") as f:
            diarization.write_rttm(f)
