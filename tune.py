"""Tune the clustering of a pipeline on the YouTube validation videos. IFADV is not used here."""

import argparse
import itertools
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile
import torch
from pyannote.core import Annotation, Segment, SlidingWindow, SlidingWindowFeature, Timeline
from pyannote.database.util import load_rttm
from threadpoolctl import threadpool_limits

from benchmark import PARTS
from der import load_pipeline, score

DATA = Path("data/youtube")
DEFAULT = (0.6, 0.07, 0.8, True)
PARAMETERS = ["threshold", "Fa", "Fb", "constrained"]
GRID = list(
    itertools.product(
        (0.5, 0.6, 0.7, 0.8),
        (0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3),
        (0.4, 0.8, 1.5, 3, 6, 12),
        (True, False),
    )
)


def validation_files():
    """Channel per validation video, and per first mix of each video."""
    videos = pd.read_csv(DATA / "videos.csv")
    videos = videos[videos.split == "development"]
    files = {f"{kind}{v}": c for kind in ("", "mix0-") for v, c in zip(videos.video_id, videos.channel)}
    return {uri: c for uri, c in files.items() if (DATA / "rttm" / f"{uri}.rttm").exists()}


def start(model):
    global pipeline
    # one process per core is faster than one process on all cores
    torch.set_num_threads(1)
    threadpool_limits(1)
    pipeline = load_pipeline(model)


def extract(job):
    """Segmentation and embeddings don't depend on the clustering, so they are computed once."""
    uri, cache = job
    if cache.exists():
        return
    file = {"uri": uri, "audio": DATA / "wav" / f"{uri}.wav"}
    segmentation = pipeline.get_segmentations(file)
    embeddings = pipeline.get_embeddings(file, segmentation, exclude_overlap=pipeline.embedding_exclude_overlap)
    window = segmentation.sliding_window
    part = cache.with_suffix(".part.npz")
    window = (window.start, window.duration, window.step)
    np.savez(part, segmentation=segmentation.data, window=window, embeddings=embeddings)
    part.rename(cache)
    print("done", uri, flush=True)


def evaluate(job):
    """Errors of every setting in the grid on one file, with and without margin."""
    uri, cache = job
    saved = np.load(cache)
    embeddings = saved["embeddings"]
    first, duration, step = saved["window"]
    segmentation = SlidingWindowFeature(saved["segmentation"], SlidingWindow(start=first, duration=duration, step=step))
    pipeline.get_segmentations = lambda *_, **__: segmentation
    pipeline.get_embeddings = lambda *_, **__: embeddings
    reference = load_rttm(DATA / "rttm" / f"{uri}.rttm").get(uri, Annotation())
    uem = Timeline([Segment(0, soundfile.info(DATA / "wav" / f"{uri}.wav").duration)])
    rows, seen = [], {}
    for setting in GRID:
        pipeline.clustering.instantiate(dict(zip(PARAMETERS[:3], setting)))
        pipeline.clustering.constrained_assignment = setting[3]
        clusters = pipeline.clustering(
            embeddings=embeddings, segmentations=segmentation, min_clusters=1, max_clusters=np.inf
        )[0].tobytes()
        # many settings end in the same clusters, scoring is the slow part
        if clusters not in seen:
            hypothesis = pipeline({"uri": uri, "audio": DATA / "wav" / f"{uri}.wav"}).speaker_diarization
            speakers = len(hypothesis.labels()) - len(reference.labels())
            results = [score(reference, hypothesis, uem, margin) for margin in (0, 0.25)]
            seen[clusters] = [(m, *(r[p] for p in PARTS), r["total"], speakers) for m, r in zip((0, 0.25), results)]
        rows += [(uri, *setting, *result) for result in seen[clusters]]
    print("scored", uri, flush=True)
    return rows


def pooled(scores):
    """DER and confusion per setting, pooled over the files."""
    sums = scores.groupby(PARAMETERS)[[*PARTS, "total"]].sum()
    return pd.DataFrame({"DER": sums[[*PARTS]].sum(axis=1) / sums.total, "confusion": sums.confusion / sums.total})


def held_out(scores, folds=5):
    """Pooled DER when the setting for each channel is chosen on the channels in the other folds."""
    fold = scores.channel.map({c: i % folds for i, c in enumerate(sorted(scores.channel.unique()))})
    parts = []
    for i in range(folds):
        best = pooled(scores[fold != i]).DER.idxmin()
        parts.append(scores[fold == i].set_index(PARAMETERS).sort_index().loc[[best]])
        print(f"fold {i}: {best}")
    chosen = pd.concat(parts)
    return chosen[[*PARTS]].sum().sum() / chosen.total.sum()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="model-nemotron")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("results/tune"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    channels = validation_files()
    jobs = [(uri, args.out / f"{uri}.npz") for uri in channels]
    with get_context("spawn").Pool(args.jobs, start, (args.model,)) as pool:
        for _ in pool.imap_unordered(extract, jobs):
            pass
        rows = [row for rows in pool.imap_unordered(evaluate, jobs) for row in rows]
    scores = pd.DataFrame(rows, columns=["uri", *PARAMETERS, "margin", *PARTS, "total", "speakers"])
    scores["channel"] = scores.uri.map(channels)
    scores.to_csv(args.out / "scores.csv", index=False)

    scores = scores[scores.margin == 0.25]
    table = pooled(scores)
    print(table.sort_values("DER").head(10).map("{:.2%}".format).to_string())
    print(f"defaults: {table.DER[DEFAULT]:.2%}, tuned on other channels: {held_out(scores):.2%}")
