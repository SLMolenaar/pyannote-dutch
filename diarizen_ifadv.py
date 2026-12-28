"""Diarize IFADV with DiariZen, writes RTTM files for benchmark.py.

Run this in the environment from https://github.com/BUTSpeechFIT/DiariZen, it needs its own fork of pyannote.
"""

import sys
from pathlib import Path

from diarizen.pipelines.inference import DiariZenPipeline

from der import embed_chunks_once

OUT = Path("results/diarizen-large-s80-v2")

pipeline = DiariZenPipeline.from_pretrained("BUT-FIT/diarizen-wavlm-large-s80-md-v2")
embed_chunks_once(pipeline)
# keeps memory low enough to run a few dialogues side by side
pipeline.segmentation_batch_size = 2

OUT.mkdir(parents=True, exist_ok=True)
for wav in sorted(Path("data/ifadv").glob("*.wav")):
    out = OUT / f"{wav.stem}.rttm"
    if out.exists() or (sys.argv[1:] and wav.stem not in sys.argv[1:]):
        continue
    diarization = pipeline(str(wav), sess_name=wav.stem)
    with open(out, "w") as f:
        diarization.write_rttm(f)
