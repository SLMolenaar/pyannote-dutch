"""Convert conversations from the Corpus Gesproken Nederlands to 16 kHz mono wav, RTTM and UEM.

The corpus needs a signed licence from https://taalmaterialen.ivdnt.org. It doesn't have to be there all at once:
converted recordings are kept, so run this again for every part and delete the originals in between.
"""

import argparse
import gzip
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile
from pyannote.core import Annotation, Segment, Timeline
from pyannote.database.util import load_rttm, load_uem

from ifadv import read_speech

DATA = Path("data/cgn")
# face-to-face conversations, interviews with teachers, business negotiations, broadcast discussions, other discussions.
# c and d are conversations as well, but over the telephone (8 kHz)
COMPONENTS = "abefg"
DEVELOPMENT = 0.05  # share of the audio


def read_labels(words, chunks, uri, pause):
    """Turns from the word times (.wrd or .awd), and the parts where the .ort file doesn't know who is speaking."""
    annotation = Annotation(uri=uri)
    for tier, segment in read_speech(words):
        # the other tiers repeat the same words in phonetic transcription
        if re.fullmatch(r"[A-Z]\d+", tier):
            annotation[segment, tier] = tier
    unknown = [s for tier, s in read_speech(chunks) if not re.fullmatch(r"[A-Z]\d+|BACKGROUND|COMMENT", tier)]
    return annotation.support(pause), Timeline(unknown, uri=uri).support()


def find_transcripts(folder):
    """{"awd": {"fn000248": path}, ...}, the files can be gzipped."""
    transcripts = {"ort": {}, "awd": {}, "wrd": {}}
    for path in folder.rglob("f[nv]*.*"):
        uri, suffix = path.name.split(".")[:2]
        if suffix in transcripts:
            transcripts[suffix][uri] = path
    return transcripts


def read(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="latin-1") as f:
        return f.read()


def convert(wav, transcripts, pause):
    uri = wav.stem
    uem = DATA / "uem" / f"{uri}.uem"
    if uem.exists():
        return
    # word times in .wrd are checked by hand, but only for a tenth of the corpus
    words = transcripts["wrd"].get(uri) or transcripts["awd"].get(uri)
    if not words or uri not in transcripts["ort"]:
        print(f"{uri}: no transcript")
        return
    chunks = read(transcripts["ort"][uri])
    annotation, unknown = read_labels(read(words), chunks, uri, pause)
    if len(annotation.labels()) < 2:
        return

    # telephone calls have one speaker per channel, which would make it too easy
    out = DATA / "wav" / f"{uri}.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", wav, "-ac", "1", "-ar", "16000", out], check=True)
    with open(DATA / "rttm" / f"{uri}.rttm", "w") as f:
        annotation.write_rttm(f)
    end = min(soundfile.info(out).duration, float(re.search(r"([\d.]+)\s+<exists>", chunks)[1]))
    # written last, so an interrupted recording is converted again
    with open(uem, "w") as f:
        unknown.gaps(Segment(0, end)).write_uem(f)


def split(speakers, durations):
    """Pick development recordings, without any speaker who is also in the training set."""
    groups = []
    for uri in sorted(speakers):
        group = {uri}
        for other in [g for g in groups if any(speakers[uri] & speakers[u] for u in g)]:
            groups.remove(other)
            group |= other
        groups.append(group)
    development, room = set(), DEVELOPMENT * sum(durations.values())
    for i in np.random.default_rng(0).permutation(len(groups)):
        duration = sum(durations[u] for u in groups[i])
        if duration <= room:
            development |= groups[i]
            room -= duration
    return development


def write_lists():
    """cgn.yml points to these lists."""
    annotations, speakers, durations = {}, {}, {}
    for path in sorted((DATA / "uem").glob("*.uem")):
        uri = path.stem
        annotations[uri] = load_rttm(DATA / "rttm" / f"{uri}.rttm")[uri]
        speakers[uri] = set(annotations[uri].labels())
        durations[uri] = load_uem(path)[uri].duration()
    development = split(speakers, durations)
    for name, uris in (("train", sorted(speakers.keys() - development)), ("development", sorted(development))):
        (DATA / f"{name}.lst").write_text("".join(f"{uri}\n" for uri in uris))
        duration = sum(durations[u] for u in uris)
        speech = sum(annotations[u].get_timeline().support().duration() for u in uris)
        overlap = sum(annotations[u].get_overlap().duration() for u in uris)
        print(f"{name}: {len(uris)} recordings, {duration / 3600:.1f} h, {overlap / max(speech, 1):.0%} overlap")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, help="folder with comp-a, comp-b, ...")
    parser.add_argument("transcripts", type=Path, help="folder with the .ort, .awd and .wrd files")
    parser.add_argument("--components", default=COMPONENTS, help="default is %(default)s")
    parser.add_argument("--pause", type=float, default=0.2, help="shorter pauses don't end a turn, in seconds")
    args = parser.parse_args()

    for folder in ("wav", "rttm", "uem"):
        (DATA / folder).mkdir(parents=True, exist_ok=True)
    transcripts = find_transcripts(args.transcripts)
    wavs = [w for c in args.components for w in sorted(args.audio.rglob(f"comp-{c}/**/*.wav"))]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda wav: convert(wav, transcripts, args.pause), wavs))
    write_lists()
