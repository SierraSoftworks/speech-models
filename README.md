# Speech models

Speech recognition models converted to run on a person's own computer in pure Rust, with
[`rten`](https://crates.io/crates/rten). Each model has a folder with the script that converts it, and each
conversion is published as a [release](https://github.com/SierraSoftworks/speech-models/releases) that
programs download. No model files are kept in the repository.

## Models

| Model | Source | Release tag | Size | Licence |
| --- | --- | --- | --- | --- |
| `nemotron-speech-streaming-en-0.6b` | [NVIDIA](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b), English, streaming, writes punctuation and capitals | `nemotron-speech-streaming-en-0.6b-int8-v<N>` | 0.7 GB | [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/) |

Measured on an Apple M1 Pro with a conversion made on that computer: 2.6% of words wrong on LibriSpeech
test-clean, and 55 ms on two threads for each 0.56 s of sound.

## Using a release

- **Fetch.** Pin a tag, download `encoder.onnx`, `encoder.data`, `decoder.onnx` and `speech.json` into one
  folder, and check them against `SHA256SUMS`. A release never changes: a new conversion gets the next `v<N>`.
- **Run.** `speech.json` holds the pieces the model writes with, the shapes of what it remembers and how sound
  is cut into bands. `verify.py` is a short reference in Python for the loop: 0.56 s of sound at a time, with
  the encoder told how much of the last stretch is sound.
- **Pass on.** Anyone who gives the files to others gives the `LICENSE` and `NOTICE` files of the release
  with them.

## Releasing

- **Run.** Actions, "Release a model", with the next version. It fetches NVIDIA's file and checks its
  SHA-256, converts it, writes down 50 LibriSpeech recordings with the result, and publishes only if fewer
  than 5% of the words are wrong.
- **By hand.** `pip install -r <model>/requirements.txt`, then `python <model>/convert.py model.nemo out/`.
  It needs Python 3.12 and about 8 GB of memory.
- **Change.** A change to `convert.py` that changes what the files take or give needs a new version and a
  matching change in the programs that read them.
