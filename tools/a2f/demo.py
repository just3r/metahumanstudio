"""Generate the two-sentence acceptance sample locally with Kokoro."""

import wave
from pathlib import Path

import numpy as np
from kokoro_onnx import Kokoro

root = Path('/mnt/data/ai-models/audio/metahuman-studio/kokoro')
tts = Kokoro(str(root / 'kokoro-v1.0.onnx'), str(root / 'voices-v1.0.bin'))
pieces = []
for text in [
    'Maybe we should meet by the blue bridge.',
    'Bring a warm coat, and please remember my camera.',
]:
    speech, rate = tts.create(text, voice='af_heart', speed=0.98, lang='en-us')
    if not pieces:
        pieces.append(np.zeros(int(rate * 0.25)))
    pieces.extend([speech, np.zeros(int(rate * 0.56))])
    print(text, rate, round(len(speech) / rate, 3))
whole = np.concatenate(pieces)
print('duration', len(whole) / rate)
Path('reports/a2f').mkdir(parents=True, exist_ok=True)
with wave.open('reports/a2f/bridge.wav', 'wb') as f:
    f.setparams((1, 2, rate, 0, 'NONE', 'not compressed'))
    f.writeframes((whole * (28500 / np.max(np.abs(whole)))).astype('<i2').tobytes())
