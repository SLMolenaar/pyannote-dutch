# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["nemo_toolkit[asr]>=3.0", "torch==2.8.*", "torchaudio==2.8.*"]
# ///
"""Diarize a folder of wav files with Streaming Sortformer v2.1, one RTTM file each."""

# torch is pinned because nemo 3.0 still needs torch.jit.script
import argparse
from pathlib import Path

from nemo.collections.asr.models import SortformerEncLabelModel

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("audio", nargs="?", type=Path, default=Path("data/ifadv"))
parser.add_argument("out", nargs="?", type=Path, default=Path("results/sortformer-v2.1"))
args = parser.parse_args()

model = SortformerEncLabelModel.from_pretrained("nvidia/diar_streaming_sortformer_4spk-v2.1")
model.eval()
# the 30 s latency preset from the model card, the most accurate one
model.sortformer_modules.chunk_len = 340
model.sortformer_modules.chunk_right_context = 40
model.sortformer_modules.fifo_len = 40
model.sortformer_modules.spkcache_update_period = 300
model.sortformer_modules.spkcache_len = 188
model.sortformer_modules._check_streaming_parameters()

args.out.mkdir(parents=True, exist_ok=True)
for wav in sorted(args.audio.glob("*.wav")):
    out = args.out / f"{wav.stem}.rttm"
    if out.exists():
        continue
    lines = []
    for segment in model.diarize(audio=[str(wav)], batch_size=1)[0]:
        start, end, speaker = segment.split()
        lines.append(f"SPEAKER {wav.stem} 1 {start} {float(end) - float(start):.3f} <NA> <NA> {speaker} <NA> <NA>\n")
    out.write_text("".join(lines))
