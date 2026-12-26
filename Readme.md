# SignSpeak
Recognises isolated American Sign Language signs in the browser and reads them aloud.

**Authors:** Dev Aggarwal and Raunak Jha . Rebuilt from [our original SignSpeakAI](https://github.com/Devagg546/Sign-speak).

## Train
1. On Kaggle, join the [asl-signs competition](https://www.kaggle.com/competitions/asl-signs) and create a notebook with its data and a GPU.
2. Run `train.py`, then download `model.onnx` and `labels.json`.

## Deploy
Put `index.html`, `model.onnx`, `labels.json`, `train.py` and this file in a public repo.
In Settings → Pages, choose "Deploy from a branch", `main`, `/ (root)`.

To run locally: `python -m http.server`, then open http://localhost:8000.

## Data credit
Google Isolated Sign Language Recognition dataset, from the Deaf Professional Arts Network and Georgia Institute of Technology, CC BY 4.0.

## Limitations
Isolated signs only. It lists words and does not translate ASL grammar. Not a substitute for an interpreter.