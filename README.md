# pyannote-dutch

How well does [pyannote](https://github.com/pyannote/pyannote-audio) tell speakers apart in Dutch conversations, and does extra training on Dutch help?

The first step is measuring. The test set is [IFADV](https://www.fon.hum.uva.nl/IFA-SpokenLanguageCorpora/IFADVcorpus/): 20 spontaneous dialogues of 15 minutes, transcribed by hand, from the University of Amsterdam. IFADV is only used for testing, never for training.

## Usage

You need [uv](https://docs.astral.sh/uv/) and ffmpeg. The pyannote model is gated: accept the conditions on its [model page](https://huggingface.co/pyannote/speaker-diarization-community-1) and create a Hugging Face token.

```bash
export HF_TOKEN=hf_...
uv run ifadv.py DVA13U    # about 60 MB, leave out the name to get all 20
uv run der.py DVA13U
```

All 20 dialogues, about 2 minutes each on a 4-core CPU:

```bash
uv run ifadv.py
uv run benchmark.py
```

Give the number of speakers with `--num-speakers 2`, or score an existing file with `der.py DVA13U --rttm file.rttm`.

## Scoring

$$\text{DER} = \frac{\text{missed} + \text{false alarm} + \text{confusion}}{\text{total speech}}$$

- Every result has two scores: strict, and with a margin of 0.25 s on each side of a turn boundary that is not scored. Overlapping speech counts in both.
- The strict score is sensitive to annotation style. IFADV ends a turn at pauses of a few tenths of a second, pyannote often runs straight through them, and that counts as false alarm.
- The two microphone channels are mixed to mono.
- Utterances with only `ggg` (laughter, coughing) are not speech. `xxx` (unintelligible) is.
- The transcripts of DVA2C and DVA12S start 6 s into the audio. Those seconds are not scored.
- Turns come from the utterance boundaries in the transcripts, so short pauses inside an utterance count as speech.

## Tests

```bash
uv run pytest
```

## Data

IFADV is released under the GPL and is not included here. R.J.J.H. van Son, W. Wesseling, E. Sanders and H. van den Heuvel, [The IFADV corpus: a free dialog video corpus](https://aclanthology.org/L08-1219/), LREC 2008.
