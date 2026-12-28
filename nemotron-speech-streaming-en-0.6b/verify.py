"""Checks a shrunk model by writing down recordings whose text is known, such as LibriSpeech's `test-clean`.

    python verify.py OUT/ RECORDINGS/ [--most 50] [--wrong 5.0]

Runs the files with onnxruntime as a program would: a stretch of sound at a time, and told where the sound ends.
Fails if more than `--wrong` percent of the words come out wrong.
"""

import argparse
import json
import sys
from pathlib import Path

import jiwer
import numpy as np
import onnxruntime
import soundfile
import torch
from nemo.collections.asr.modules import AudioToMelSpectrogramPreprocessor

KINDS = {"tensor(float)": np.float32, "tensor(int32)": np.int32, "tensor(int64)": np.int64}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path)
    parser.add_argument("recordings", type=Path)
    parser.add_argument("--most", type=int, default=50)
    parser.add_argument("--wrong", type=float, default=5.0)
    asked = parser.parse_args()

    told = json.loads((asked.model / "speech.json").read_text())
    encoder = onnxruntime.InferenceSession(asked.model / "encoder.onnx")
    decoder = onnxruntime.InferenceSession(asked.model / "decoder.onnx")
    mel = told["mel"]
    measure = AudioToMelSpectrogramPreprocessor(
        sample_rate=16000,
        normalize="NA",
        window_size=mel["window"] / 16000,
        window_stride=mel["hop"] / 16000,
        features=mel["bands"],
        n_fft=mel["fft"],
        dither=0.0,
        pad_to=0,
    ).eval()

    said = {}
    for texts in asked.recordings.rglob("*.trans.txt"):
        for line in texts.read_text().splitlines():
            name, text = line.split(" ", 1)
            said[name] = (texts.with_name(name + ".flac"), text)
    want, got = [], []
    for name in sorted(said)[: asked.most]:
        file, text = said[name]
        sound, rate = soundfile.read(file, dtype="float32")
        if rate != 16000:
            sys.exit(f"{file} is not at 16 kHz")
        with torch.no_grad():
            rows, count = measure(input_signal=torch.from_numpy(sound)[None], length=torch.tensor([len(sound)]))
        heard = hear(told, encoder, decoder, rows[0, :, : int(count)].numpy())
        want.append(plain(text))
        got.append(plain(heard))
        print(f"{name}\t{heard.strip()}")
    wrong = 100 * jiwer.wer(want, got)
    print(f"{len(want)} recordings, words wrong: {wrong:.2f}%")
    if wrong > asked.wrong:
        sys.exit(f"More than {asked.wrong}% of the words are wrong")


def hear(told, encoder, decoder, rows):
    """What the model writes for `rows`, the bands of one recording with a column for each hundredth of a second."""
    pieces, frames, again = told["pieces"], told["frames"], told["again"]
    kinds = {given.name: KINDS[given.type] for given in encoder.get_inputs() + decoder.get_inputs()}
    memory = {
        "channel": np.zeros(told["channel"], np.float32),
        "time": np.zeros(told["time"], np.float32),
        "length": np.zeros(1, kinds["length"]),
    }
    state, cell = np.zeros(told["state"], np.float32), np.zeros(told["state"], np.float32)
    rows = np.concatenate([np.zeros((rows.shape[0], again), np.float32), rows], axis=1)
    last, text = len(pieces), ""
    for start in range(0, rows.shape[1] - again, frames):
        sound = rows[:, start : start + again + frames]
        real = sound.shape[1]
        # The last stretch is filled up, and the model is told how much of it is sound.
        sound = np.pad(sound, ((0, 0), (0, again + frames - real)))
        given = {"sound": sound[None], "real": np.array([real], kinds["real"]), **memory}
        steps, many, memory["channel"], memory["time"], memory["length"] = encoder.run(None, given)
        for step in range(int(many[0])):
            # No more pieces than a step of 80 ms can hold.
            for _ in range(10):
                given = {
                    "heard": steps[:, :, step : step + 1],
                    "last": np.array([[last]], kinds["last"]),
                    "count": np.ones(1, kinds["count"]),
                    "state": state,
                    "cell": cell,
                }
                scores, _, state_next, cell_next = decoder.run(None, given)
                piece = int(scores.argmax())
                if piece >= len(pieces):
                    break
                last, state, cell = piece, state_next, cell_next
                text += pieces[piece].replace("\u2581", " ")
    return text


def plain(text):
    """The words alone: no capitals and no punctuation."""
    text = text.lower().replace("-", " ")
    return " ".join("".join(letter for letter in text if letter.isalnum() or letter in "' ").split())


if __name__ == "__main__":
    main()
