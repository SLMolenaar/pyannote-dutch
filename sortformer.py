# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["nemo_toolkit[asr]>=3.0", "torch==2.8.*", "torchaudio==2.8.*"]
# ///
"""Diarize IFADV with Streaming Sortformer v2.1, writes RTTM files for benchmark.py."""

# torch is pinned because nemo 3.0 still needs torch.jit.script
import sys
from pathlib import Path

from nemo.collections.asr.models import SortformerEncLabelModel

OUT = Path("results/sortformer-v2.1")

model = SortformerEncLabelModel.from_pretrained("nvidia/diar_streaming_sortformer_4spk-v2.1")
model.eval()
# the 30 s latency preset from the model card, the most accurate one
model.sortformer_modules.chunk_len = 340
model.sortformer_modules.chunk_right_context = 40
model.sortformer_modules.fifo_len = 40
model.sortformer_modules.spkcache_update_period = 300
model.sortformer_modules.spkcache_len = 188
model.sortformer_modules._check_streaming_parameters()

OUT.mkdir(parents=True, exist_ok=True)
for wav in sorted(Path("data/ifadv").glob("*.wav")):
    out = OUT / f"{wav.stem}.rttm"
    if out.exists() or (sys.argv[1:] and wav.stem not in sys.argv[1:]):
        continue
    lines = []
    for segment in model.diarize(audio=[str(wav)], batch_size=1)[0]:
        start, end, speaker = segment.split()
        lines.append(f"SPEAKER {wav.stem} 1 {start} {float(end) - float(start):.3f} <NA> <NA> {speaker} <NA> <NA>\n")
    out.write_text("".join(lines))
