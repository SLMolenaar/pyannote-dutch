# pyannote-dutch

A version of [pyannote](https://github.com/pyannote/pyannote-audio) community-1 (speaker diarization: who speaks when) that is fine-tuned on Dutch conversations, with the code to train and test it.

On [IFADV](https://www.fon.hum.uva.nl/IFA-SpokenLanguageCorpora/IFADVcorpus/), 20 spontaneous Dutch dialogues of 15 minutes from the University of Amsterdam, it makes 40% fewer errors than the original and is better on every dialogue. IFADV was only used for testing, never for training.

| Model | DER with 0.25 s margin | DER strict |
|---|---|---|
| community-1 | 8.7% | 23.2% |
| community-1, fine-tuned (this repo) | 5.2% | 17.3% |
| [Sortformer v2.1](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1) | 5.1% | 13.3% |
| [DiariZen large-s80-v2](https://github.com/BUTSpeechFIT/DiariZen) | 2.8% | 9.5% |

DiariZen is the most accurate, but its weights are not for commercial use. See [Results](#results) for the details and the weak spots.

## Usage

You need [uv](https://docs.astral.sh/uv/) and ffmpeg. The original pyannote pipeline is still used for everything but the segmentation, and it is gated: accept the conditions on its [model page](https://huggingface.co/pyannote/speaker-diarization-community-1) and create a Hugging Face token.

```bash
export HF_TOKEN=hf_...
uv run diarize.py recording.wav
```

This prints the start, end and speaker of every turn. Add `--num-speakers 2` if you know the number, and `--rttm out.rttm` to save the result.

To use the model in your own pyannote code:

```python
import torch
from pyannote.audio import Pipeline

pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-community-1")
weights = torch.load("model/segmentation.pt", weights_only=True)
pipeline._segmentation.model.load_state_dict(weights["state_dict"])
```

## Results

All 20 dialogues, pooled. The interval is a 95% bootstrap over dialogues.

| Model | Scoring | Missed | False alarm | Confusion | DER | 95% interval |
|---|---|---|---|---|---|---|
| community-1 | strict | 4.4% | 15.3% | 3.5% | 23.2% | 21.3-25.2% |
| community-1 | 0.25 s margin | 1.3% | 5.0% | 2.4% | 8.7% | 7.5-10.0% |
| community-1, YouTube | strict | 7.2% | 7.7% | 3.8% | 18.7% | 16.9-20.6% |
| community-1, YouTube | 0.25 s margin | 2.3% | 1.1% | 2.6% | 6.0% | 4.8-7.3% |
| community-1, YouTube + mixes | strict | 5.7% | 9.2% | 3.5% | 18.4% | 16.6-20.3% |
| community-1, YouTube + mixes | 0.25 s margin | 1.7% | 1.8% | 2.3% | 5.9% | 4.8-7.1% |
| community-1, more YouTube + mixes | strict | 6.2% | 7.8% | 3.3% | 17.3% | 15.6-19.1% |
| community-1, more YouTube + mixes | 0.25 s margin | 1.8% | 1.2% | 2.2% | 5.2% | 4.1-6.5% |
| Sortformer v2.1 | strict | 9.6% | 2.1% | 1.6% | 13.3% | 11.7-15.8% |
| Sortformer v2.1 | 0.25 s margin | 3.1% | 0.4% | 1.6% | 5.1% | 3.2-7.9% |
| DiariZen large-s80-v2 | strict | 7.8% | 1.5% | 0.2% | 9.5% | 8.8-10.3% |
| DiariZen large-s80-v2 | 0.25 s margin | 2.5% | 0.2% | 0.1% | 2.8% | 2.1-3.6% |

The three fine-tuned models are described under [Training](#training). Training on the YouTube audio alone lowers the DER with margin by 2.7 points (95% interval 1.9-3.5) and helps on 19 of the 20 dialogues. All of the gain is in false alarm. Missed speech goes up and confusion does not improve. In turns shorter than 1 s, 35% of the speech is missed or given to the wrong speaker, against 27% before.

Adding mixed conversations with more overlap does not change the DER measurably: the difference with margin is 0.1 points (95% interval from 0.5 lower to 0.2 higher). It does trade errors, with less missed speech and more false alarm, and brings the short turns back to 30%. Four dialogues (DVA10O, DVA12S, DVA17AC and DVA19AG) hold most of the remaining confusion.

With about four times as many videos the DER with margin drops another 0.7 points (95% interval 0.4-0.9). This model makes 40% fewer errors than community-1 with margin and is better on all 20 dialogues. In turns shorter than 1 s, 31% of the speech is still missed or given to the wrong speaker. With margin it scores the same as its teacher Sortformer overall (5.2% against 5.1%), but Sortformer is better on 18 of the 20 dialogues with strict scoring and on 13 with margin.

DiariZen beats community-1 on every dialogue. It uses the same kind of pipeline as pyannote, with a WavLM model for the segmentation step. Its weights are CC BY-NC 4.0, so not for commercial use. IFADV only has two speakers per dialogue, each recorded with their own microphone, so real meetings will probably be harder for all of them.

Sortformer beats community-1 on 18 of the 20 dialogues with margin. It fails on DVA12S (31.9%), where it splits one speaker into two. With those two merged the DER is 3.0%.

Two thirds of the strict community-1 false alarm is in pauses of up to 1 s. community-1 finds two speakers in every dialogue, so `--num-speakers 2` gives the same result. Per dialogue its DER with margin runs from 4.9% (DVA3E) to 15.7% (DVA19AG), and the worst ones are mostly speaker confusion.

Maarten Smeets measured community-1 and Sortformer on 10 of these dialogues before, in [dia](https://github.com/MaartenSmeets/dia/blob/main/docs/COMPARISON.md). The scoring there is different, so the numbers cannot be compared directly.

## Benchmark

```bash
uv run ifadv.py DVA13U    # about 60 MB, leave out the name to get all 20
uv run der.py DVA13U
```

All 20 dialogues, 2 to 4 minutes each on a 4-core CPU, for the original and the fine-tuned model:

```bash
uv run ifadv.py
uv run benchmark.py
uv run benchmark.py --segmentation model/segmentation.pt
```

Sortformer runs in its own environment, `benchmark.py` then scores the RTTM files it writes:

```bash
uv run sortformer.py
uv run benchmark.py --model sortformer-v2.1
```

DiariZen has to be installed from [its repository](https://github.com/BUTSpeechFIT/DiariZen) first. Expect 25 to 45 minutes per dialogue on a CPU. In that environment:

```bash
python diarizen_ifadv.py
```

and score it with `uv run benchmark.py --model diarizen-large-s80-v2`.

Give the number of speakers with `--num-speakers 2`, or score an existing file with `der.py DVA13U --rttm file.rttm`.

## Training

The training data is Dutch interviews, debates and podcasts from [YouTube Commons](https://huggingface.co/datasets/Rijgersberg/YouTube-Commons-nl-audio) (CC BY 4.0), at most 10 minutes per video and 8 videos per channel. The first two models used 175 videos (4 per channel, 139 of the training videos have several speakers), the third one 733 (512 with several speakers). The labels are not made by hand, they are the output of Sortformer v2.1. Channels in the validation set do not occur in the training set.

```bash
uv run youtube.py
uv run sortformer.py data/youtube/wav data/youtube/rttm
uv run finetune.py
uv run benchmark.py --segmentation models/youtube/<checkpoint>.ckpt
```

The real conversations have little overlap in their labels (2% of the speech, IFADV has 12%). `mix.py` cuts out the turns and puts them together again as new conversations, with 16% overlap and many short replies. Voices in a mix always come from the same video, and the pauses are filled with the background noise of that video. To train on both:

```bash
uv run mix.py
uv run finetune.py --mixed --epochs 5 --out models/more
```

Only the segmentation model of community-1 is trained (1.5 million parameters), so this also works on a CPU: the first two runs took 1 hour and 45 minutes on 4 cores, the third almost 8 hours. On the validation set the error went from 19.5% to 16.3% without the mixes, and from 22.4% to 19.9% with the mixes, which are then also in the validation set. With more videos, which also changes the validation set, it went from 22.2% to 18.2%. In all runs the last epoch was the best one. The result of the last run is `model/segmentation.pt`. [youtube_videos.csv](youtube_videos.csv) lists the videos it was trained and validated on.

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

## License and data

The code is MIT. `model/segmentation.pt` is CC BY 4.0, like the [community-1 model](https://huggingface.co/pyannote/speaker-diarization-community-1) by pyannote that it was trained from.

- The YouTube audio is CC BY 4.0 by the channels in [youtube_videos.csv](youtube_videos.csv), collected in YouTube Commons. It is not included here.
- IFADV is released under the GPL and is not included here either. R.J.J.H. van Son, W. Wesseling, E. Sanders and H. van den Heuvel, [The IFADV corpus: a free dialog video corpus](https://aclanthology.org/L08-1219/), LREC 2008.
