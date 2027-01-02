"""DER over all IFADV dialogues, with a bootstrap confidence interval."""

import argparse
from pathlib import Path

import numpy as np

from der import MODEL, diarize, load_pipeline, results_dir, score_dialogue
from ifadv import TRANSCRIPTS

PARTS = ("missed detection", "false alarm", "confusion")


def bootstrap(errors, totals, draws=10_000):
    """95% interval of the pooled DER, resampling whole dialogues."""
    rng = np.random.default_rng(0)
    sample = rng.integers(len(errors), size=(draws, len(errors)))
    return np.percentile(errors[sample].sum(1) / totals[sample].sum(1), [2.5, 97.5])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dialogues", nargs="*", metavar="DIALOGUE", help="default is all 20")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--num-speakers", type=int)
    parser.add_argument("--segmentation", type=Path, help="a checkpoint from finetune.py")
    parser.add_argument("--unconstrained", action="store_true", help="see load_pipeline in der.py")
    args = parser.parse_args()

    dialogues = args.dialogues or list(TRANSCRIPTS)
    out = results_dir(args.model, args.num_speakers, args.segmentation, not args.unconstrained)
    # finished dialogues are kept, so a stopped run can be continued
    todo = [d for d in dialogues if not (out / f"{d}.rttm").exists()]
    if todo:
        pipeline = load_pipeline(args.model, args.segmentation, not args.unconstrained)
        for dialogue in todo:
            diarize(pipeline, dialogue, out / f"{dialogue}.rttm", args.num_speakers)
            print("done", dialogue, flush=True)

    for title, margin in (("strict", 0), ("0.25 s margin", 0.25)):
        print(f"\n{title:<14}  missed  false alarm  confusion    DER")
        results = [score_dialogue(d, out / f"{d}.rttm", margin) for d in dialogues]
        parts = np.array([[r[p] for p in PARTS] for r in results])
        totals = np.array([r["total"] for r in results])
        for name, p, t in [*zip(dialogues, parts, totals), ("all", parts.sum(0), totals.sum())]:
            missed, false_alarm, confusion = p / t
            print(f"{name:<14}  {missed:6.1%}  {false_alarm:11.1%}  {confusion:9.1%}  {p.sum() / t:5.1%}")
        low, high = bootstrap(parts.sum(1), totals)
        print(f"95% interval of the DER: {low:.1%} to {high:.1%}")
