# pyannote-dutch

pyannote's [community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) speaker diarization, with the segmentation model fine-tuned on Dutch. There are two versions: the first was trained on labels from Sortformer, the second on labels from its successor Nemotron. On the 20 [IFADV](https://www.fon.hum.uva.nl/IFA-SpokenLanguageCorpora/IFADVcorpus/) dialogues the second makes about 40% fewer errors than the original, and it's better on every one of them. IFADV was only used for testing.

| Model                                                                                | DER (0.25 s margin) | DER (strict) |
|--------------------------------------------------------------------------------------|---|---|
| [community-1](https://huggingface.co/pyannote/speaker-diarization-community-1)       | 8.7% | 23.2% |
| First model: community-1, fine-tuned on Sortformer labels | 5.2% | 17.3% |
| [Second model](https://huggingface.co/SLMolenaar/pyannote-dutch): community-1, fine-tuned on Nemotron labels | 5.2% | 13.8% |
| Second model, without the clustering constraint | 4.6% | 13.4% |
| [Sortformer v2.1](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1) | 5.1% | 13.3% |
| [Nemotron 3 Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization) | 3.5% | 9.7% |
| [DiariZen large-s80-v2](https://github.com/BUTSpeechFIT/DiariZen)                    | 2.8% | 9.5% |

DiariZen is clearly better, but its weights are non-commercial (CC BY-NC 4.0). Nemotron comes close and can be used commercially.

## Usage

You need [uv](https://docs.astral.sh/uv/), ffmpeg and a Hugging Face token. The pyannote pipeline is gated, so accept the terms on its [model page](https://huggingface.co/pyannote/speaker-diarization-community-1) first.

```bash
export HF_TOKEN=hf_...
uv run diarize.py recording.wav
```

This uses the second model, `--model model` the first. Optional: `--num-speakers 2` and `--rttm out.rttm`.

In your own code, load the second model from [Hugging Face](https://huggingface.co/SLMolenaar/pyannote-dutch) like any pyannote pipeline:

```python
from pyannote.audio import Pipeline

pipeline = Pipeline.from_pretrained("SLMolenaar/pyannote-dutch")
pipeline.clustering.constrained_assignment = False  # fewer speaker mix-ups, see Clustering
diarization = pipeline("recording.wav").speaker_diarization
```

Only the segmentation model is fine-tuned. The embedding model and PLDA are loaded from community-1, so its terms still apply.

On Apple silicon with torch 2.16, pyannote can fail with `RuntimeError: could not create a primitive`. Turning off oneDNN fixes it, which `diarize.py` already does: `torch.backends.mkldnn.enabled = False`.

## Results

Some things worth knowing:

- Almost all of the improvement comes from fewer false alarms (speech detected in pauses). Short turns are still the weak spot: in turns under 1 s, the second model misses 28% of the speech or gives it to the wrong speaker.
- With the margin both models score about the same as Sortformer, which labeled the data for the first. Sortformer still wins on most dialogues, especially with strict scoring, but it fails on DVA12S (31.9%) by splitting one speaker in two.
- Switching to Nemotron labels lowers the strict DER by 3.5 points, on all 20 dialogues. With the margin there is no difference, so the gain is mostly in where turns start and stop. What's left with the margin is mostly speaker confusion (2.2%).
- IFADV has two speakers per dialogue, each on their own mic. Real meetings will be harder for all of these models.

<details>
<summary>Full breakdown of the results above</summary>
 
Pooled over all 20 dialogues, with a 95% bootstrap interval over dialogues.
 
| Model | Scoring | Missed | False alarm | Confusion | DER | 95% interval |
|---|---|---|---|---|---|---|
| community-1 | strict | 4.4% | 15.3% | 3.5% | 23.2% | 21.3-25.2% |
| community-1 | 0.25 s margin | 1.3% | 5.0% | 2.4% | 8.7% | 7.5-10.0% |
| First model, round 1 | strict | 7.2% | 7.7% | 3.8% | 18.7% | 16.9-20.6% |
| First model, round 1 | 0.25 s margin | 2.3% | 1.1% | 2.6% | 6.0% | 4.8-7.3% |
| First model, round 2 | strict | 5.7% | 9.2% | 3.5% | 18.4% | 16.6-20.3% |
| First model, round 2 | 0.25 s margin | 1.7% | 1.8% | 2.3% | 5.9% | 4.8-7.1% |
| First model | strict | 6.2% | 7.8% | 3.3% | 17.3% | 15.6-19.1% |
| First model | 0.25 s margin | 1.8% | 1.2% | 2.2% | 5.2% | 4.1-6.5% |
| Second model | strict | 6.4% | 4.3% | 3.1% | 13.8% | 12.4-15.1% |
| Second model | 0.25 s margin | 2.0% | 1.0% | 2.2% | 5.2% | 4.1-6.3% |
| Second model, unconstrained | strict | 6.4% | 4.3% | 2.7% | 13.4% | 12.2-14.7% |
| Second model, unconstrained | 0.25 s margin | 2.0% | 1.0% | 1.6% | 4.6% | 3.6-5.7% |
| Sortformer v2.1 | strict | 9.6% | 2.1% | 1.6% | 13.3% | 11.7-15.8% |
| Sortformer v2.1 | 0.25 s margin | 3.1% | 0.4% | 1.6% | 5.1% | 3.2-7.9% |
| Nemotron 3 Diarization | strict | 8.4% | 1.2% | 0.1% | 9.7% | 8.9-10.6% |
| Nemotron 3 Diarization | 0.25 s margin | 3.1% | 0.3% | 0.0% | 3.5% | 2.8-4.3% |
| DiariZen large-s80-v2 | strict | 7.8% | 1.5% | 0.2% | 9.5% | 8.8-10.3% |
| DiariZen large-s80-v2 | 0.25 s margin | 2.5% | 0.2% | 0.1% | 2.8% | 2.1-3.6% |
 
</details>
 
Maarten Smeets compared community-1 and Sortformer on 10 of these dialogues in [dia](https://github.com/MaartenSmeets/dia/blob/main/docs/COMPARISON.md), but he scored them differently, so the numbers don't line up.
 
## Benchmark
 
```bash
uv run ifadv.py
uv run benchmark.py
uv run benchmark.py --model model
uv run benchmark.py --model model-nemotron
uv run benchmark.py --model model-nemotron --unconstrained
uv run compare.py results/model-nemotron results/model-nemotron-unconstrained
```
 
For a single dialogue, `uv run der.py DVA13U`.
 
Sortformer: `uv run sortformer.py`, then `uv run benchmark.py --model sortformer-v2.1`.
 
Nemotron: `uv run nemotron.py`, then `uv run benchmark.py --model nemotron-3`.
 
DiariZen: install it from [its repo](https://github.com/BUTSpeechFIT/DiariZen), run `python diarizen_ifadv.py` in that environment, then `uv run benchmark.py --model diarizen-large-s80-v2`.
 
## Training
 
The data is Dutch interviews, debates and podcasts from [YouTube Commons](https://huggingface.co/datasets/Rijgersberg/YouTube-Commons-nl-audio), at most 10 minutes per video. Nobody labeled it by hand, the labels come from another diarization model. Validation channels don't appear in the training set. Only the segmentation model is trained (1.5M parameters). The videos are listed in [youtube_videos.csv](youtube_videos.csv).

The labels have very little overlap (2% of the speech, against 12% in IFADV). `mix.py` fixes that by cutting turns out and stitching them into new conversations, with about 16% overlap and lots of short replies. Voices in a mix always come from the same video.

### First model: Sortformer labels

```bash
uv run youtube.py
uv run sortformer.py data/youtube/wav data/youtube/rttm
uv run mix.py
uv run finetune.py --mixed --epochs 5 --out models/more
```

It took three rounds:

1. 175 videos, without mixes: 2.7 points lower DER with margin, all of it from fewer false alarms.
2. The same plus mixes: no measurable difference. It misses less speech but has more false alarms.
3. 733 videos plus mixes: another 0.7 points down. This is the one in `model/`.

### Second model: Nemotron labels

After that I labeled the same 733 videos again with [Nemotron 3 Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization), Sortformer's successor, made new mixes from those labels and trained once more from community-1. Everything else stayed the same. This is the one in `model-nemotron/`.

```bash
uv run youtube.py
uv run nemotron.py data/youtube/wav data/youtube/rttm
uv run mix.py
uv run finetune.py --mixed --epochs 5 --out models/nemotron
```

| Model | DER (0.25 s margin) | DER (strict) | Turns under 1 s missed or wrong |
|---|---|---|---|
| community-1 | 8.7% | 23.2% | 27% |
| First model | 5.2% | 17.3% | 31% |
| Second model | 5.2% | 13.8% | 28% |

The labeling scripts skip files that already have labels, so use an empty `data/youtube/rttm` when switching. A run that was stopped continues with `--resume models/nemotron/last.ckpt`.

## Clustering

`tune.py` compares clustering settings on the 82 validation videos and one mix of each of the 47 that have one, scored against the Nemotron labels. IFADV plays no part in it. It needs the wav files, labels and mixes from the training steps. It also scores perfect clustering, to show how much there is left to gain.

```bash
uv run tune.py
```

- community-1's own values (threshold 0.6, Fa 0.07, Fb 0.8) came out best of the 168 combinations with the constraint below, and within 0.03 points of the best without it, so those stay.
- What does help is `constrained_assignment = False`. By default, pyannote never gives two voices in the same 10 s chunk to the same speaker. If the segmentation model splits one person in two, one half is then forced onto someone else.
- On the validation files that lowers the DER with margin from 9.7% to 9.2%. On IFADV, run once after the choice was made, it goes from 5.2% to 4.6% (95% interval of the difference: 0.3 to 0.9 points), all of it speaker confusion. It's better on 16 dialogues, the same on 3 and worse on 1.

The training and validation videos have no video, channel or title in common. Comparing the transcripts of training, validation and IFADV by runs of 8 words didn't turn up any shared recordings either.

## Scoring
 
$$\text{DER} = \frac{\text{missed} + \text{false alarm} + \text{confusion}}{\text{total speech}}$$
 
Every result is scored twice: strict, and with 0.25 s around each turn boundary left unscored. Overlap counts in both. The strict score mostly punishes annotation style: IFADV ends a turn at short pauses, pyannote often runs through them, and two thirds of community-1's strict false alarm is in pauses of up to 1 s.
 
Smaller details: both mic channels are mixed to mono, `ggg` (laughter, coughing) isn't speech but `xxx` (unintelligible) is, and the first 6 s of DVA2C and DVA12S aren't scored because the transcripts start later.
 
## Tests
 
```bash
uv run pytest
```
 
## Next steps

On the validation files, 5.2% of the speech still goes to the wrong speaker, against 2.1% with perfect clustering. The clustering settings are tuned now, so the embedding model is where I'd look next.

## License and data
 
The code is MIT. The models in `model/` and `model-nemotron/` are CC BY 4.0, like the [community-1 model](https://huggingface.co/pyannote/speaker-diarization-community-1) they were trained from.
 
- The YouTube audio is CC BY 4.0 by the channels in [youtube_videos.csv](youtube_videos.csv), collected in YouTube Commons. It is not included.
- IFADV is GPL and isn't included either. R.J.J.H. van Son, W. Wesseling, E. Sanders and H. van den Heuvel, [The IFADV corpus: a free dialog video corpus](https://aclanthology.org/L08-1219/), LREC 2008.
- The labels for the first model were generated with [Sortformer v2.1](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1) (NVIDIA Open Model License). NVIDIA claims no ownership of the model's outputs. The model itself isn't included.
- The labels for the second model were generated with [Nemotron 3 Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization) (OpenMDW-1.1), which puts no restrictions on outputs. It isn't included either.

## AI statement

I use AI as a tool, but I'm responsible for the result. It shouldn't cost me quality, my understanding of what I build, or what I learn from it. I used Claude Code to assist writing code. I reviewed all of it and changed it where needed.