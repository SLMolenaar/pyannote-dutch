# /// script
# requires-python = ">=3.10"
# dependencies = ["huggingface_hub", "pandas", "pyarrow"]
# ///
"""Download Dutch interviews, debates and podcasts from YouTube Commons (CC BY 4.0) as 16 kHz mono wav.

Labels come from sortformer.py, see the README.
"""

import subprocess
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

REPO = "Rijgersberg/YouTube-Commons-nl-audio"
DATA = Path("data/youtube")
TOPICS = (
    r"interview|gesprek|podcast|debat|talkshow|aflevering|uitzending|te gast|gasten|spreekt met|praat met|"
    r"vergadering|commissie|webinar|dialoog|discussie|panel"
)


def select():
    videos = pd.read_parquet(hf_hub_download(REPO, "data/train-00000-of-00001.parquet", repo_type="dataset"))
    videos = videos[(videos.language == "nl") & (videos.confidence > 0.9)]
    text = videos.title.fillna("") + " " + videos.description.fillna("")
    videos = videos[text.str.contains(TOPICS, case=False)]
    # short transcripts are mostly music and clips
    videos = videos[videos.transcription.str.split().str.len() > 500]
    # one video per channel is not enough data, but a few channels should not dominate either
    videos = videos.drop_duplicates("video_id").groupby("channel_id").head(8)
    # split by channel, hosts come back in every video of theirs
    dev = videos.channel_id.map(lambda c: zlib.crc32(c.encode()) % 8 == 0)
    return videos.assign(split=dev.map({True: "development", False: "train"}))


def convert(video_id, path):
    out = DATA / "wav" / f"{video_id}.wav"
    if out.exists():
        return
    source = hf_hub_download(REPO, path, repo_type="dataset")
    # skip the intro tune, and take at most 10 minutes per video
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-ss", "30", "-t", "600", "-i", source, "-ac", "1", "-ar", "16000", out],
        check=True,
    )
    # 32000 bytes per second, less than a minute is not worth keeping
    if out.stat().st_size < 60 * 32000:
        out.unlink()


if __name__ == "__main__":
    (DATA / "wav").mkdir(parents=True, exist_ok=True)
    videos = select()
    files = {Path(f).stem: f for f in HfApi().list_repo_files(REPO, repo_type="dataset") if f.startswith("audiofiles/")}
    videos = videos[videos.video_id.isin(files)]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(convert, videos.video_id, videos.video_id.map(files)))
    videos = videos[videos.video_id.map(lambda v: (DATA / "wav" / f"{v}.wav").exists())]
    # CC BY needs attribution, so keep track of what was used
    videos[["video_id", "split", "channel", "title", "video_link"]].to_csv(DATA / "videos.csv", index=False)
    print(videos.split.value_counts().to_string())
