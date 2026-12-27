"""One private Audio2Face-3D inference. No sound or geometry saved by the worker."""

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.optimize import nnls
from scipy.special import softmax

ROOT = Path('/mnt/data/ai-models/audio/metahuman-studio')
FACE = ROOT / 'Audio2Face-3D-v3.0'
STYLE = ROOT / 'Audio2Emotion-v2.2'
RATE = 16000
FPS = 60
PROFILES = ('Claire', 'James', 'Mark')


def session(folder, device):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 6
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    providers = ['CPUExecutionProvider']
    if device == 'CUDA':
        providers.insert(
            0,
            (
                'CUDAExecutionProvider',
                {'arena_extend_strategy': 'kSameAsRequested'},
            ),
        )
    model = ort.InferenceSession(str(folder / 'network.onnx'), opts, providers=providers)
    if device == 'CUDA' and model.get_providers()[0] != 'CUDAExecutionProvider':
        raise RuntimeError('CUDA-provider unavailable')
    return model


def conditioning(samples, count, device, mood):
    # Audio2Emotion is used only as internal conditioning for Audio2Face.
    # No classification or intermediate signal is returned to the caller.
    style = np.zeros((count, 10), dtype='f')
    if mood == 'neutral':
        return style
    if mood == 'warm':
        style[:, 6] = 0.25
        return style
    cfg = json.loads((STYLE / 'model_config.json').read_text())['post_processing_config']
    names = json.loads((STYLE / 'network_info.json').read_text())['emotions']
    model = session(STYLE, device)
    padded = np.pad(samples, (15000, 31000))
    centers = np.arange(0, len(samples) + 4000, 4000)
    logits = []
    for i in range(0, len(centers), 4):
        audio = np.stack([padded[t : t + 30000] for t in centers[i : i + 4]])
        logits.append(model.run(['output'], {'input_values': audio})[0])
    weights = softmax(np.concatenate(logits), axis=1)
    for k, name in enumerate(names):
        dest = cfg['emotion_correspondence'][name]
        if dest >= 0:
            style[:, dest] = cfg['emotion_strength'] * np.interp(
                np.arange(count) * RATE / FPS, centers, weights[:, k]
            )
    return gaussian_filter1d(style, 6, axis=0)


class Solver:
    """Fit the bundled ARKit basis on the reference facial surface, then discard geometry."""

    def __init__(self, profile):
        cfg = json.loads((FACE / f'bs_skin_config_{profile}.json').read_text())['blendshape_params']
        with np.load(FACE / f'bs_skin_{profile}.npz', allow_pickle=False) as data:
            active = np.array(cfg['bsSolveActivePoses'], bool)
            self.names = data['poseNames'][1:][active].astype(str).tolist()
            self.mask = data['frontalMask']
            self.basis = np.stack([data[name][self.mask].ravel() for name in self.names])
        groups = np.array(cfg['bsSolveSymmetryPoses'])[active]
        gram = (self.basis @ self.basis.T).astype(float)
        for group in set(groups) - {-1}:
            a, b = np.flatnonzero(groups == group)
            v = np.zeros(len(groups))
            v[a], v[b] = 1, -1
            gram += np.outer(v, v) * 25
        gram += np.diag(np.maximum(0.9, 0.012 * gram.diagonal()))
        self.factor = np.linalg.cholesky(gram)
        self.inverse = np.linalg.inv(self.factor)

    def project(self, pred):
        skin = pred[:, :72006].reshape(len(pred), -1, 3)
        skin = np.ascontiguousarray(skin[:, self.mask, :]).reshape(len(pred), -1)
        rhs = (skin @ self.basis.T) @ self.inverse.T
        return np.stack([nnls(self.factor.T, r)[0] for r in rhs])


def predict(samples, style, profile, device, seed):
    solver = Solver(profile)
    net = session(FACE, device)
    inputs = {
        'identity': np.eye(3, dtype='f')[[PROFILES.index(profile)]],
        'input_latents': np.zeros((2, 2, 1, 256), 'f'),
    }
    rng = np.random.default_rng(seed)
    padded = np.pad(samples, (RATE, RATE))
    results = []
    distances = []
    # SDK diffusion frame clock: one-second windows, half-second stride,
    # 15 frames of context on each side and a recurrent state across windows.
    for start in range(-RATE, len(samples) - 4000, 8000):
        first = (start + 4000) * FPS // RATE
        inputs['window'] = padded[None, start + RATE : start + 2 * RATE]
        inputs['emotion'] = style[np.clip(np.arange(first, first + 30), 0, len(style) - 1)][None]
        inputs['noise'] = rng.standard_normal((1, 3, 60, 88831), dtype='f')
        prediction, inputs['input_latents'] = net.run(['prediction', 'output_latents'], inputs)
        lo, hi = max(0, -first), min(30, len(style) - first)
        if lo < hi:
            y = prediction[0, 15 + lo : 15 + hi]
            results.append(solver.project(y))
            face = y[:, :72006].reshape(len(y), -1, 3)
            upper = face[:, [5698, 20036], 1].mean(axis=1)
            lower = face[:, [5769, 18807, 21621], 1].mean(axis=1)
            distances.append(np.column_stack([upper - lower, upper, lower, -y[:, -6]]))
    weights = np.concatenate(results)
    if len(weights) != len(style) or not np.isfinite(weights).all():
        raise ValueError('Invalid prediction length or weights')
    return dict(
        zip(
            solver.names + ['gap', 'upper', 'lower', 'teeth'],
            np.column_stack([weights, np.concatenate(distances)]).T,
            strict=True,
        )
    )


def ease(value):
    x = np.clip(value, 0, 1)
    return x * x * (3 - 2 * x)


def retarget(raw, samples):
    # The NVIDIA "mouthClose" deformation is additive. Studio instead seals
    # the rims at the current jaw angle. Measure the actual opposing margins
    # of the v3 template so a rounded vowel is not mistaken for a closed lip.
    count = len(raw['gap'])
    times = np.arange(count) / FPS

    def smooth(a, sigma=1.05):
        return gaussian_filter1d(a, sigma, mode='nearest')

    d = {k: smooth(v) for k, v in raw.items()}
    silent = np.pad(samples, (0, (-len(samples)) % 160))
    rms = np.sqrt(np.mean(silent.reshape(-1, 160) ** 2, axis=1))
    # Gate hallucinated movement in padded context. Energy never drives jaw phase.
    active = np.interp(times, np.arange(len(rms)) * 0.01, rms) > max(
        0.002, np.percentile(rms, 90) * 0.024
    )

    speech = smooth(maximum_filter1d(active.astype(float), 11), 1.85)
    if not active.any():
        raise ValueError('silent')
    gap = np.maximum(0, d.pop('gap') - 0.025)
    teeth = np.maximum(0, d.pop('teeth') - 0.11)
    upper = d.pop('upper')
    d.pop('lower')
    # A full-open Studio jaw rotates the chin by roughly 15 degrees. Both
    # the lip gap and the lower lip target include some jaw displacement.
    # Compress wide vowels smoothly to avoid counting the opening twice.
    opening = 0.226 * gap + 0.052 * teeth + 0.026 * d['jawOpen']
    d['jawOpen'] = 0.414 * np.tanh(opening / 0.414)
    d['mouthClose'] = 1 - ease((gap - 0.025) / 0.16)
    opened = 1 - d['mouthClose']
    d['mouthPucker'] *= 0.84
    d['mouthFunnel'] *= 0.42
    d['mouthRollUpper'] *= 0.31
    d['mouthRollLower'] *= 0.36
    d['mouthShrugLower'] *= 0.44
    d['mouthShrugUpper'] = d['mouthShrugUpper'] * 0.27 + 0.20 * np.maximum(0, upper)
    d['jawForward'] *= 0.23
    for side in ['Left', 'Right']:
        for k, f in [
            ('mouthSmile', 0.64),
            ('mouthStretch', 0.9),
            ('mouthPress', 0.56),
            ('mouthFrown', 0.36),
            ('mouthDimple', 0.6),
            ('mouthLowerDown', 0.30),
            ('noseSneer', 0.55),
            ('eyeSquint', 0.53),
        ]:
            d[k + side] *= f
        d['mouthUpperUp' + side] = (
            0.68 * d['mouthUpperUp' + side] + 0.24 * d['jawOpen'] + 0.35 * np.maximum(0, upper)
        )
        d['cheekSquint' + side] += 0.23 * d['mouthSmile' + side] + 0.12 * d['jawOpen']
        d['eyeBlink' + side] = ease((d['eyeBlink' + side] - 0.07) / 0.7)
    for k in d:
        if k.startswith('mouth') and k not in (
            'mouthClose',
            'mouthPressLeft',
            'mouthPressRight',
        ):
            d[k] *= 0.18 + 0.82 * opened
        if k.startswith(('mouth', 'jaw', 'nose')):
            d[k] *= speech
        else:
            d[k] *= 0.43 + 0.57 * smooth(speech, 6)
    # One soft blink in a long inter-phrase pause. Leave the actual network
    # blink intact if present. No edits to consonants or lip timing here.
    quiet = np.diff(np.r_[False, ~active, False].astype(int))
    previous = -2
    blinks = []
    for a, b in zip(np.flatnonzero(quiet == 1), np.flatnonzero(quiet == -1)):
        if a < 24 or b > count - 12 or b - a < 15 or a / FPS - previous < 1.6:
            continue
        t = (a + 0.45 * (b - a)) / FPS
        if max(d['eyeBlinkLeft'][a - 9 : b + 9]) > 0.35:
            continue
        blink = ease((times - t + 0.105) / 0.093) * (1 - ease((times - t - 0.024) / 0.18))
        for s in ['Left', 'Right']:
            d['eyeBlink' + s] = np.maximum(blink, d['eyeBlink' + s])
        blinks.append(t)
        previous = t
    edge = ease((times + 0.016) / 0.095) * ease((len(samples) / RATE - times) / 0.105)
    channels = {k: np.clip(v * edge, 0, 1) for k, v in d.items()}
    return channels, blinks


def generate(pcm, profile, mood, device, seed=7):
    audio = np.frombuffer(pcm, '<i2').astype('f') / 32768
    audio -= np.mean(audio)
    peak = np.max(np.abs(audio))
    if peak < 0.0005:
        raise ValueError('silent')
    audio *= min(8, 0.88 / peak)
    count = int(np.ceil(len(audio) * FPS / RATE))
    start = time.monotonic()
    style = conditioning(audio, count, device, mood)
    mid = time.monotonic()
    raw = predict(audio, style, profile, device, seed)
    data, blinks = retarget(raw, audio)
    frames = [
        {k: round(float(v[i]), 5) for k, v in data.items() if v[i] > 0.00005} for i in range(count)
    ]
    return {
        'model': 'Audio2Face-3D v3.0',
        'conditioning': 'Audio2Emotion v2.2' if mood == 'auto' else mood,
        'profile': profile,
        'device': device,
        'seconds': len(audio) / RATE,
        'fps': FPS,
        'timestamps': [i / FPS for i in range(len(frames))],
        'frames': frames,
        'addedBlinks': len(blinks),
        'styleSeconds': round(mid - start, 3),
        'faceSeconds': round(time.monotonic() - mid, 3),
        'peakMiB': round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('profile', choices=PROFILES)
    parser.add_argument('mood', choices=['auto', 'neutral', 'warm'])
    parser.add_argument('device', choices=['CUDA', 'CPU'])
    args = parser.parse_args()
    pcm = sys.stdin.buffer.read(RATE * 2 * 36 + 1)
    if len(pcm) % 2 or not RATE // 2 <= len(pcm) <= RATE * 2 * 36:
        raise SystemExit(2)
    try:
        result = generate(pcm, args.profile, args.mood, args.device)
    except ValueError as exc:
        if str(exc) == 'silent':
            raise SystemExit(3)
        raise
    print(json.dumps(result, allow_nan=False, separators=(',', ':')))


if __name__ == '__main__':
    main()
