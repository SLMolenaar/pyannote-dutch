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

The segmentation model of pyannote's [community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) speaker diarization, fine-tuned on Dutch. On the 20 [IFADV](https://www.fon.hum.uva.nl/IFA-SpokenLanguageCorpora/IFADVcorpus/) dialogues it makes about 40% fewer errors than the original, and it's better on every one of them. IFADV was only used for testing.

Code, training and benchmark: [github.com/SLMolenaar/pyannote-dutch](https://github.com/SLMolenaar/pyannote-dutch).

## Usage

The community-1 pipeline is gated, so accept its terms on its [model page](https://huggingface.co/pyannote/speaker-diarization-community-1) first. Then load it and swap in these weights:

```python
import torch
from huggingface_hub import hf_hub_download
from pyannote.audio import Pipeline

pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-community-1")
path = hf_hub_download("SLMolenaar/pyannote-dutch", "segmentation.pt")
weights = torch.load(path, weights_only=True)
pipeline._segmentation.model.load_state_dict(weights["state_dict"])

diarization = pipeline("recording.wav").speaker_diarization
```

## Results

DER on the 20 IFADV dialogues, pooled.

| Model | DER (0.25 s margin) | DER (strict) |
|---|---|---|
| community-1 | 8.7% | 23.2% |
| community-1, fine-tuned (this model) | 5.2% | 17.3% |
| [Sortformer v2.1](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1) | 5.1% | 13.3% |
| [DiariZen large-s80-v2](https://github.com/BUTSpeechFIT/DiariZen) | 2.8% | 9.5% |

DiariZen is clearly better, but its weights are non-commercial (CC BY-NC 4.0).

## Limitations

- Almost all of the improvement is from fewer false alarms (speech detected in pauses). Short turns are still the weak spot: in turns under 1 s, 31% of the speech is missed or given to the wrong speaker.
- It was only tested on IFADV: two speakers per dialogue, each on their own mic. Real meetings will be harder.

## Training

Only the segmentation model is trained (1.5M parameters). The data is 733 Dutch interviews, debates and podcasts from [YouTube Commons](https://huggingface.co/datasets/Rijgersberg/YouTube-Commons-nl-audio), at most 10 minutes per video, plus conversations stitched together from them for more overlap. Nobody labeled it by hand: the labels come from Sortformer v2.1.

## License

CC BY 4.0, like the [community-1 model](https://huggingface.co/pyannote/speaker-diarization-community-1) it was trained from.

- The YouTube audio is CC BY 4.0 by the channels listed in [youtube_videos.csv](https://github.com/SLMolenaar/pyannote-dutch/blob/main/youtube_videos.csv).
- The training labels were generated with Sortformer v2.1 (NVIDIA Open Model License). Its outputs aren't covered by that license, and the model itself isn't included.
