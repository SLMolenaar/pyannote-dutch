"""Download IFADV dialogues and convert them to 16 kHz mono wav, RTTM and UEM."""

import argparse
import re
import subprocess
from pathlib import Path
from urllib.request import urlretrieve

from pyannote.core import Annotation, Segment

URL = "https://www.fon.hum.uva.nl/IFA-SpokenLanguageCorpora/IFADVcorpus"
DATA = Path("data/ifadv")
DURATION = 900  # every recording is cut to exactly 15 minutes

# Some dialogues ship several versions of the same transcript. Corr files replace
# the ORIGINAL ones. For DVA2C and DVA12S the unshifted transcript is 6 s out of
# sync with the audio.
TRANSCRIPTS = {
    "DVA1A": "DVA1A_15min_3rd_pass",
    "DVA2C": "DVA2C_15min_3rd_passShift6.04511",
    "DVA3E": "DVA3E_15min_3rd_passCorr358_090707",
    "DVA4C": "DVA4C_15min_3rd_passCorr477_100707",
    "DVA6H": "DVA6H_15min_3rd_pass",
    "DVA7B": "DVA7B_15min_3rd_passCorr741_160707",
    "DVA8K": "DVA8K_15min_3rd_passCorr443_170707",
    "DVA9M": "DVA9M_15min_3rd_pass",
    "DVA10O": "DVA10O_15min_3rd_pass",
    "DVA11Q": "DVA11Q_15min_3rd_pass",
    "DVA12S": "DVA12S_15min_3rd_passShift6.031230",
    "DVA13U": "DVA13U_15min_3rd_pass",
    "DVA14W": "DVA14W_15min_3rd_pass",
    "DVA15Y": "DVA15Y_15min_3rd_pass",
    "DVA16AA": "DVA16AA_15min_3rd_pass",
    "DVA17AC": "DVA17AC_15min_3rd_pass",
    "DVA19AG": "DVA19AG_15min_3rd_pass",
    "DVA20AI": "DVA20AI_15min_3rd_pass",
    "DVA22AL": "DVA22AL_15min_3rd_pass",
    "DVA24AK": "DVA24AK_15min_3rd_pass",
}


def read_speech(text):
    """Yield (tier, segment) for every interval with speech in a short-format Praat TextGrid."""
    for tier in re.split(r'"(?:Interval|Text)Tier"', text)[1:]:
        name = re.match(r'\s*"(.*?)"', tier)[1]
        for start, end, words in re.findall(r'([\d.]+)\s+([\d.]+)\s+"((?:[^"]|"")*)"', tier):
            # ggg is laughter, coughing etc. without words, often written as "ggg."
            if re.search(r"\w", words.replace("ggg", "")):
                yield name, Segment(float(start), float(end))


def read_textgrid(text, uri):
    """Turn a short-format Praat TextGrid into a pyannote Annotation."""
    annotation = Annotation(uri=uri)
    for speaker, segment in read_speech(text):
        if speaker in ("spreker1", "spreker2"):
            annotation[segment, speaker] = speaker
    # consecutive utterances of one speaker touch each other, support() joins them
    return annotation.support()


def fetch(path):
    target = DATA / "raw" / Path(path).name
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(target.name + ".part")
        urlretrieve(f"{URL}/{path}", part)
        part.rename(target)
    return target


def prepare(dialogue):
    flac = fetch(f"Speech/{dialogue}.flac")
    transcript = fetch(f"Annotations/ort/{TRANSCRIPTS[dialogue]}.ort")

    # the two speakers are on separate channels, which would make it too easy
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", flac, "-ac", "1", "-ar", "16000", DATA / f"{dialogue}.wav"],
        check=True,
    )
    text = transcript.read_text(encoding="latin-1")
    annotation = read_textgrid(text, dialogue)
    with open(DATA / f"{dialogue}.rttm", "w") as f:
        annotation.write_rttm(f)

    # shifted transcripts say nothing about the first 6 s, so leave those out of the scoring
    end = float(re.search(r"([\d.]+)\s+<exists>", text)[1])
    (DATA / f"{dialogue}.uem").write_text(f"{dialogue} 1 {end - DURATION:.3f} {DURATION}\n")
    print(f"{dialogue}: {annotation.get_timeline().duration():.0f} s of speech in {len(annotation)} turns")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dialogues", nargs="*", metavar="DIALOGUE", help="e.g. DVA13U, default is all 20")
    args = parser.parse_args()
    for dialogue in args.dialogues or TRANSCRIPTS:
        prepare(dialogue)
