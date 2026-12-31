"""Fine-tune the segmentation model of community-1 on the YouTube data."""

import argparse
from pathlib import Path

import lightning
import pandas as pd
import soundfile
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from pyannote.audio import Model
from pyannote.audio.tasks import SpeakerDiarization
from pyannote.database import registry

from der import MODEL

DATA = Path("data/youtube")


def write_protocol(mixed):
    """youtube.yml points to these lists and UEM files."""
    (DATA / "uem").mkdir(exist_ok=True)
    for split, videos in pd.read_csv(DATA / "videos.csv").groupby("split"):
        # videos with one speaker or none teach the model nothing about turns
        uris = [v for v in videos.video_id if count_speakers(DATA / "rttm" / f"{v}.rttm") > 1]
        print(f"{split}: {len(uris)} of {len(videos)} videos have several speakers")
        if mixed:
            uris += [p.stem for v in uris for p in sorted((DATA / "rttm").glob(f"mix?-{v}.rttm"))]
        (DATA / f"{split}.lst").write_text("\n".join(uris) + "\n")
        for uri in uris:
            duration = soundfile.info(DATA / "wav" / f"{uri}.wav").duration
            (DATA / "uem" / f"{uri}.uem").write_text(f"{uri} 1 0.000 {duration:.3f}\n")


def count_speakers(rttm):
    return len({line.split()[7] for line in rttm.read_text().splitlines()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--mixed", action="store_true", help="add the conversations from mix.py")
    parser.add_argument("--out", type=Path, default=Path("models/youtube"))
    parser.add_argument("--resume", type=Path, help="continue from this checkpoint")
    args = parser.parse_args()

    lightning.seed_everything(0)
    write_protocol(args.mixed)
    registry.load_database("youtube.yml")
    protocol = registry.get_protocol("YouTube.SpeakerDiarization.Dutch")

    model = Model.from_pretrained(MODEL, subfolder="segmentation")
    # same chunks and classes as the pretrained model, so its output layer can be kept
    specifications = model.specifications
    model.task = SpeakerDiarization(
        protocol,
        duration=specifications.duration,
        max_speakers_per_chunk=len(specifications.classes),
        max_speakers_per_frame=specifications.powerset_max_classes,
        batch_size=32,
        num_workers=2,
    )
    model.configure_optimizers = lambda: torch.optim.Adam(model.parameters(), lr=args.lr)

    monitor, mode = model.task.val_monitor
    checkpoint = ModelCheckpoint(args.out, filename="{epoch}", monitor=monitor, mode=mode, save_last=True)
    trainer = lightning.Trainer(
        # inference mode would break fit() after validate()
        inference_mode=False,
        max_epochs=args.epochs,
        gradient_clip_val=0.5,
        callbacks=[checkpoint],
        logger=lightning.pytorch.loggers.CSVLogger(args.out, name="", version=""),
    )
    if not args.resume:
        trainer.validate(model)
    trainer.fit(model, ckpt_path=args.resume, weights_only=False)
    print("best:", checkpoint.best_model_path, float(checkpoint.best_model_score))
