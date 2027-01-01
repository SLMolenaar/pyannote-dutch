from pyannote.core import Segment

from cgn import read_labels, split


def textgrid(**tiers):
    lines = ['File type = "ooTextFile short"', '"TextGrid"', "", "0", "10", "<exists>", str(len(tiers))]
    for name, intervals in tiers.items():
        lines += ['"IntervalTier"', f'"{name}"', "0", "10", str(len(intervals))]
        for start, end, words in intervals:
            lines += [str(start), str(end), f'"{words}"']
    return "\n".join(lines)


WORDS = textgrid(
    N00001=[(0, 1, "ja"), (1, 1.1, ""), (1.1, 2, "dat"), (2, 3, ""), (3, 4, "!xxx weet ik"), (4, 5, "ggg")],
    N00001_FON=[(0, 1, "ja"), (1, 10, "dAt")],
    N00001_SEG=[(0, 10, "j")],
    V40002=[(0, 3.5, ""), (3.5, 6, "nee")],
)
CHUNKS = textgrid(
    N00001=[(0, 2, "ja dat")],
    UNKNOWN=[(0, 7, ""), (7, 8, "hallo")],
    BACKGROUND=[(8, 9, "blaffende hond")],
    COMMENT=[(0, 10, "veel ruis")],
)


def test_read_labels():
    annotation, unknown = read_labels(WORDS, CHUNKS, "x", pause=0.2)
    turns = [(s.start, s.end, label) for s, _, label in annotation.itertracks(yield_label=True)]
    assert turns == [(0, 2, "N00001"), (3, 4, "N00001"), (3.5, 6, "V40002")]
    assert list(unknown) == [Segment(7, 8)]


def test_split_keeps_speakers_apart():
    # every recording shares a speaker with the next one, in groups of three
    speakers = {f"fn{i:03}": {f"N{i}", f"N{i + 1}" if i % 3 < 2 else f"N{i}"} for i in range(300)}
    development = split(speakers, dict.fromkeys(speakers, 600))
    train = speakers.keys() - development
    assert 10 <= len(development) <= 15
    assert not set().union(*(speakers[u] for u in development)) & set().union(*(speakers[u] for u in train))
