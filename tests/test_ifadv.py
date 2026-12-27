import pytest
from pyannote.core import Annotation, Segment, Timeline

from der import score
from ifadv import read_textgrid

TEXTGRID = '''File type = "ooTextFile short"
"TextGrid"

0
10
<exists>
3
"IntervalTier"
"spreker1"
0
10
4
0
2.5
"zie je van die ""uhm"""
2.5
4
"in de metro"
4
6
""
6
10
"ggg."
"IntervalTier"
"spreker2"
0
10
3
0
3
""
3
5
"ggg ja"
5
10
""
"TextTier"
"opmerkingen"
0
10
1
7
"ruis"
'''


def test_read_textgrid():
    turns = [(s.start, s.end, label) for s, _, label in read_textgrid(TEXTGRID, "x").itertracks(yield_label=True)]
    assert turns == [(0, 4, "spreker1"), (3, 5, "spreker2")]


def test_overlap_counts_towards_der():
    reference = read_textgrid(TEXTGRID, "x")
    hypothesis = Annotation(uri="x")
    hypothesis[Segment(0, 4)] = "A"
    hypothesis[Segment(4, 5)] = "B"
    hypothesis[Segment(9, 10)] = "B"

    result = score(reference, hypothesis, Timeline([Segment(0, 10)]))
    assert result["total"] == pytest.approx(6)
    assert result["missed detection"] == pytest.approx(1)
    assert result["false alarm"] == pytest.approx(1)
    assert result["diarization error rate"] == pytest.approx(2 / 6)


def test_margin_ignores_small_boundary_errors():
    reference, hypothesis = Annotation(uri="x"), Annotation(uri="x")
    reference[Segment(1, 4)] = "spreker1"
    hypothesis[Segment(0.8, 4.2)] = "A"
    uem = Timeline([Segment(0, 10)])

    assert score(reference, hypothesis, uem)["false alarm"] == pytest.approx(0.4)
    assert score(reference, hypothesis, uem, margin=0.25)["false alarm"] == pytest.approx(0)
