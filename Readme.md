# SIGN SPEAK AI

Sign with your hands and hear it spoken. SIGN SPEAK AI recognises 250 American Sign Language (ASL) signs from a webcam, entirely in the browser.

**Live demo:** https://raunakjha13.github.io/sign-speak-v2/

## Features
- Recognises 250 isolated ASL signs
- Builds simple sentences and reads them aloud
- Word list with links to look up each sign
- Results page with the training curve
- Video stays on your device

## How it works
1. MediaPipe tracks both hands and seven upper-body points.
2. Each sign is resampled to 32 frames.
3. A temporal convolution and self-attention model, trained in PyTorch, classifies it.
4. ONNX Runtime Web runs the model in the browser.

## Results
| Measure | Value |
|---|---|
| Accuracy on unseen signers | **56.0%** |
| Best validation accuracy | 58.6% |
| Signs | 250 |
| Recorded examples | 94,477 |
| Training epochs | 60 |

Test signers were not used in training or validation. Webcam accuracy may be lower.

## Run locally
```bash
git clone https://github.com/raunakjha13/sign-speak-v2.git
cd sign-speak-v2
python -m http.server
```
Open http://localhost:8000. You need a webcam and an internet connection.

## Retrain the model
1. Join the [asl-signs competition](https://www.kaggle.com/competitions/asl-signs) on Kaggle and create a GPU notebook with its data.
2. Run `!pip install onnx`, then the code in `train.py`.
3. Download `model.onnx` and `labels.json` into this folder.

## Usage tips
Keep your shoulders and hands in view. Make one sign, lower your hands, then make the next. Pause for 3 seconds to hear the sentence.

## Limitations
This recognises single signs and joins them using simple rules. It does not translate ASL grammar and is not a substitute for an interpreter.

## Authors
Raunak Jha and Dev Aggarwal. This is a rebuild of our first version, [SignSpeakAI](https://github.com/Devagg546/Sign-speak), which recognised 93 words.

## Data credit
[Google Isolated Sign Language Recognition](https://www.kaggle.com/competitions/asl-signs) dataset, from the Deaf Professional Arts Network and Georgia Institute of Technology, licensed CC BY 4.0.