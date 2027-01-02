"""Compare the results of two models on IFADV, dialogue by dialogue."""

import argparse
from pathlib import Path

import numpy as np

from benchmark import PARTS, bootstrap
from der import score_dialogue
from ifadv import TRANSCRIPTS


def errors(folder, margin):
    """Seconds of error and of speech per dialogue."""
    results = [score_dialogue(d, folder / f"{d}.rttm", margin) for d in TRANSCRIPTS]
    return np.array([sum(r[p] for p in PARTS) for r in results]), np.array([r["total"] for r in results])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path, help="folder with RTTM files, e.g. results/model-nemotron")
    parser.add_argument("after", type=Path)
    args = parser.parse_args()

    for title, margin in (("strict", 0), ("0.25 s margin", 0.25)):
        before, totals = errors(args.before, margin)
        after, _ = errors(args.after, margin)
        change = after - before
        low, high = bootstrap(change, totals)
        # less than 0.05 s on 15 minutes counts as the same
        better, worse = (change < -0.05).sum(), (change > 0.05).sum()
        print(f"{title}: {before.sum() / totals.sum():.1%} to {after.sum() / totals.sum():.1%}")
        print(f"  95% interval of the change: {100 * low:.2f} to {100 * high:.2f} points")
        print(f"  better on {better} dialogues, same on {len(change) - better - worse}, worse on {worse}")
