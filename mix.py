"""Mix the turns of each YouTube video into a new conversation, with more overlap and short turns than the original."""

from pathlib import Path

import numpy as np
import pandas as pd
import soundfile
from pyannote.core import Annotation, Segment
from pyannote.database.util import load_rttm

DATA = Path("data/youtube")
RATE = 16000
SHORT = 1.0
MIXES = 3  # per video, each with other turns and timing


def fade(audio, seconds=0.01):
    ramp = np.linspace(0, 1, int(seconds * RATE))
    audio = audio.copy()
    audio[: len(ramp)] *= ramp
    audio[-len(ramp) :] *= ramp[::-1]
    return audio


def turns_of(annotation):
    """Turns per speaker without any overlap, so that a cut contains one voice."""
    overlap = annotation.get_overlap()
    turns = {}
    for turn, _, speaker in annotation.itertracks(yield_label=True):
        if 0.3 <= turn.duration <= 15 and not overlap.crop(turn):
            turns.setdefault(speaker, []).append(turn)
    return {s: t for s, t in turns.items() if len(t) >= 5 and sum(x.duration for x in t) > 20}


def plan(turns, rng):
    """List of (start, turn, speaker) and the total duration."""
    speakers = sorted(turns)
    length = min(600, sum(t.duration for s in speakers for t in turns[s]))
    short = {s: [t for t in turns[s] if t.duration < SHORT] for s in speakers}
    placed, end, speaker = [], 1.0, None
    free = dict.fromkeys(speakers, 0.0)
    while end < length:
        speaker = rng.choice([s for s in speakers if s != speaker])
        turn = turns[speaker][rng.integers(len(turns[speaker]))]
        # 40% of the turns start before the previous one has ended
        gap = -rng.uniform(0.1, 1.5) if rng.random() < 0.4 else rng.exponential(0.4)
        start = max(end + gap, free[speaker] + 0.2)
        placed.append((start, turn, speaker))
        free[speaker] = start + turn.duration
        # "ja" and "hm" from the others while this speaker goes on
        at = start + rng.exponential(4)
        while at < start + turn.duration - SHORT:
            other = rng.choice([s for s in speakers if s != speaker])
            if short[other] and at > free[other] + 0.2:
                reply = short[other][rng.integers(len(short[other]))]
                placed.append((at, reply, other))
                free[other] = at + reply.duration
            at += SHORT + rng.exponential(4)
        end = max(end, free[speaker])
    return placed, end + 1


def mix(uri, name, rng):
    annotation = load_rttm(DATA / "rttm" / f"{uri}.rttm").get(uri, Annotation())
    turns = turns_of(annotation)
    if len(turns) < 2:
        return None
    audio, _ = soundfile.read(DATA / "wav" / f"{uri}.wav", dtype="float32")

    def cut(segment):
        return audio[int(segment.start * RATE) : int(segment.end * RATE)]

    # the pauses get the background noise of the video, digital silence would give them away
    pauses = [fade(cut(p)) for p in annotation.get_timeline().support().gaps() if p.duration > 0.3]
    # a loud pause is music or speech that Sortformer missed
    speech = np.concatenate([cut(t) for s in turns.values() for t in s])
    pauses = [p for p in pauses if (p**2).mean() < 0.1 * (speech**2).mean()]
    if sum(map(len, pauses)) < 3 * RATE:
        return None
    placed, duration = plan(turns, rng)
    noise = np.concatenate(pauses)
    out = np.resize(noise, int(duration * RATE))
    labels = Annotation(uri=name)
    for i, (start, turn, speaker) in enumerate(placed):
        clip = fade(cut(turn))
        at = int(start * RATE)
        out[at : at + len(clip)] += clip[: len(out) - at]
        labels[Segment(start, start + turn.duration), i] = speaker
    soundfile.write(DATA / "wav" / f"{name}.wav", out / max(1, np.abs(out).max()), RATE)
    with open(DATA / "rttm" / f"{name}.rttm", "w") as f:
        labels.write_rttm(f)
    return labels


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    for split, videos in pd.read_csv(DATA / "videos.csv").groupby("split"):
        mixes = [m for uri in videos.video_id for i in range(MIXES) if (m := mix(uri, f"mix{i}-{uri}", rng))]
        speech = sum(m.get_timeline().support().duration() for m in mixes)
        overlap = sum(m.get_overlap().duration() for m in mixes)
        lengths = np.array([s.duration for m in mixes for s in m.itersegments()])
        print(
            f"{split}: {len(mixes)} mixes, {speech / 3600:.1f} h of speech, {overlap / speech:.0%} overlap, "
            f"{(lengths < SHORT).mean():.0%} of the turns under 1 s"
        )
