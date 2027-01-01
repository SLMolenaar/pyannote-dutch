---
license: cc-by-4.0
language: nl
base_model: pyannote/speaker-diarization-community-1
datasets:
- Rijgersberg/YouTube-Commons-nl-audio
metrics:
- der
pipeline_tag: voice-activity-detection
library_name: pyannote-audio
tags:
- pyannote
- speaker-diarization
- dutch
---

# pyannote-dutch

pyannote's [community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) speaker diarization, with the segmentation model fine-tuned on Dutch. On the 20 [IFADV](https://www.fon.hum.uva.nl/IFA-SpokenLanguageCorpora/IFADVcorpus/) dialogues it makes about 40% fewer errors than the original, and it's better on every one of them. IFADV was only used for testing.

This is the second version, trained on labels from [Nemotron 3 Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization). The first was trained on labels from Sortformer v2.1 and is still [on GitHub](https://github.com/SLMolenaar/pyannote-dutch/tree/main/model).

Code, training and benchmark: [github.com/SLMolenaar/pyannote-dutch](https://github.com/SLMolenaar/pyannote-dutch).

## Usage

Only the segmentation model is fine-tuned and stored here. The embedding model and PLDA are loaded from community-1, which is gated, so accept its terms on its [model page](https://huggingface.co/pyannote/speaker-diarization-community-1) first. Then:

```python
from pyannote.audio import Pipeline

pipeline = Pipeline.from_pretrained("SLMolenaar/pyannote-dutch", token="hf_...")
diarization = pipeline("recording.wav").speaker_diarization
```

On Apple silicon with torch 2.16, pyannote can fail with `RuntimeError: could not create a primitive`. Turning off oneDNN fixes it: `torch.backends.mkldnn.enabled = False`.

## Results

DER on the 20 IFADV dialogues, pooled.

| Model | DER (0.25 s margin) | DER (strict) |
|---|---|---|
| community-1 | 8.7% | 23.2% |
| community-1, fine-tuned on Sortformer labels | 5.2% | 17.3% |
| community-1, fine-tuned on Nemotron labels (this model) | 5.2% | 13.8% |
| [Sortformer v2.1](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1) | 5.1% | 13.3% |
| [Nemotron 3 Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization) | 3.5% | 9.7% |
| [DiariZen large-s80-v2](https://github.com/BUTSpeechFIT/DiariZen) | 2.8% | 9.5% |

DiariZen is clearly better, but its weights are non-commercial (CC BY-NC 4.0). Nemotron itself also scores better and can be used commercially.

## Limitations

- Short turns are still the weak spot: in turns under 1 s, 28% of the speech is missed or given to the wrong speaker.
- Speaker confusion (2.2% with the margin) is no better than in the first version. Only the segmentation model was trained.
- It was only tested on IFADV: two speakers per dialogue, each on their own mic. Real meetings will be harder.

## Training

Only the segmentation model is trained (1.5M parameters). The data is 733 Dutch interviews, debates and podcasts from [YouTube Commons](https://huggingface.co/datasets/Rijgersberg/YouTube-Commons-nl-audio), at most 10 minutes per video, plus conversations stitched together from them for more overlap. Nobody labeled it by hand: the labels come from Nemotron 3 Diarization.

## License

CC BY 4.0, like the [community-1 model](https://huggingface.co/pyannote/speaker-diarization-community-1) it was trained from.

- The YouTube audio is CC BY 4.0 by the channels listed in [youtube_videos.csv](https://github.com/SLMolenaar/pyannote-dutch/blob/main/youtube_videos.csv).
- The training labels were generated with Nemotron 3 Diarization (OpenMDW-1.1), which puts no restrictions on outputs. The model itself isn't included.
