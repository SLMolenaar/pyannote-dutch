"""Diarize one IFADV dialogue with pyannote and print the DER."""

import argparse
import os
from pathlib import Path

from pyannote.database.util import load_rttm, load_uem
from pyannote.metrics.diarization import DiarizationErrorRate

DATA = Path("data/ifadv")
MODEL = "pyannote/speaker-diarization-community-1"


def load_pipeline(model, segmentation=None, constrained=True):
    import torch
    from pyannote.audio import Pipeline

    # ponytail: oneDNN's LSTM fails on a batch of one on Apple silicon (torch 2.16), drop this once torch fixes it
    torch.backends.mkldnn.enabled = False
    pipeline = Pipeline.from_pretrained(model, token=os.environ.get("HF_TOKEN"))
    if torch.cuda.is_available():
        pipeline.to(torch.device("cuda"))
    if segmentation:
        checkpoint = torch.load(segmentation, map_location="cpu", weights_only=False)
        pipeline._segmentation.model.load_state_dict(checkpoint["state_dict"])
    # by default two voices in the same 10 s chunk can never be the same speaker, even if they sound the same
    pipeline.clustering.constrained_assignment = constrained
    embed_chunks_once(pipeline)
    return pipeline


def embed_chunks_once(pipeline):
    """pyannote runs the embedding network on the same audio chunk once per local speaker.

    Running it once with all speaker masks gives the same embeddings in a third of the time.
    """
    speakers = len(pipeline._segmentation.model.specifications.classes)
    pipeline.embedding_batch_size = 4 * speakers
    model = pipeline._embedding.model_
    forward = model.forward

    def forward_once(waveforms, weights=None):
        if weights is None:
            return forward(waveforms)
        return forward(waveforms[::speakers], weights=weights.unflatten(0, (-1, speakers))).flatten(0, 1)

    model.forward = forward_once


def results_dir(model, num_speakers=None, segmentation=None, constrained=True):
    name = model.split("/")[-1]
    if segmentation:
        name += f"-{segmentation.parent.name}"
    if not constrained:
        name += "-unconstrained"
    return Path("results") / (f"{name}-{num_speakers}spk" if num_speakers else name)


def diarize(pipeline, dialogue, out, num_speakers=None):
    hypothesis = pipeline(DATA / f"{dialogue}.wav", num_speakers=num_speakers).speaker_diarization
    hypothesis.uri = dialogue
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        hypothesis.write_rttm(f)


def score(reference, hypothesis, uem, margin=0):
    """Overlapping speech is included, margin is in seconds on each side of a turn boundary."""
    # pyannote.metrics takes the total width of the collar
    return DiarizationErrorRate(collar=2 * margin, skip_overlap=False)(reference, hypothesis, uem=uem, detailed=True)


def score_dialogue(dialogue, rttm, margin=0):
    reference = load_rttm(DATA / f"{dialogue}.rttm")[dialogue]
    uem = load_uem(DATA / f"{dialogue}.uem")[dialogue]
    return score(reference, load_rttm(rttm)[dialogue], uem, margin)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dialogue", help="e.g. DVA13U")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--num-speakers", type=int)
    parser.add_argument("--segmentation", type=Path, help="a checkpoint from finetune.py")
    parser.add_argument("--rttm", type=Path, help="score this file instead of running a model")
    args = parser.parse_args()

    rttm = args.rttm
    if not rttm:
        rttm = results_dir(args.model, args.num_speakers, args.segmentation) / f"{args.dialogue}.rttm"
        diarize(load_pipeline(args.model, args.segmentation), args.dialogue, rttm, args.num_speakers)

    strict = score_dialogue(args.dialogue, rttm)
    lenient = score_dialogue(args.dialogue, rttm, margin=0.25)
    print(f"{args.dialogue:<18} strict  0.25 s margin")
    for part in ("missed detection", "false alarm", "confusion"):
        print(f"{part:<18} {strict[part] / strict['total']:6.1%}  {lenient[part] / lenient['total']:13.1%}")
    print(f"{'DER':<18} {strict['diarization error rate']:6.1%}  {lenient['diarization error rate']:13.1%}")
