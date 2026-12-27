"""Add the verified motion curves and updated importer to a *copy* of a Studio export."""

from pathlib import Path
import hashlib
import json
import runpy
import subprocess
import sys
import wave
import zipfile


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def package(source, dest, motion=None, audio=None):
    if source.resolve() == dest.resolve():
        raise ValueError('Valitse uusi vertailupaketin nimi.')
    root = Path('unreal')
    compare = runpy.run_path(str(root / '07_compare.py'))
    with zipfile.ZipFile(source) as old:
        manifest = json.loads(old.read('manifest.json'))
        if motion is not None:
            frames = compare['read_clip'](motion, manifest['job'])
            curve = json.loads(motion.read_text())
            if not audio or curve['name'] != 'Audio2Face':
                raise ValueError('Valitse Audio2Face-liike ja sitä vastaava WAV.')
            with wave.open(str(audio), 'rb') as sound:
                seconds = sound.getnframes() / sound.getframerate()
                if abs(seconds - curve['audio']['seconds']) > 1 / 30 or not (
                    0 <= (len(frames) - 1) / 30 - seconds < 1 / 30 + 1e-6
                ):
                    raise ValueError('Tarkista äänen ja liikkeen kestot.')
        else:
            script = """import {defaultClips} from './frontend/face/performance.js';
    const clips = defaultClips();
    import {sampleClip} from './frontend/face/export.js';
    console.log(JSON.stringify(clips.map(([label,keys])=>[label,sampleClip(keys)])));"""
            clips = json.loads(subprocess.check_output(['node', '--input-type=module', '-e', script]))
            frames = []
            segments = []
            for name, items in clips:
                segments.append(dict(name=name, first=len(frames), last=len(frames) + len(items) - 1))
                frames.extend(items)
            curve = dict(
                format='studio.motion.v1',
                fps=30,
                job=manifest['job'],
                name='Studio Phase 4',
                frames=frames,
                segments=segments,
            )
        channels, missing = compare['controls'](frames)
        if missing:
            raise ValueError(missing)
        updates = {
            name: (root / name).read_bytes()
            for name in ['studio_ue.py', 'OHJE.md', '07_compare.py']
        }
        updates['motion.json'] = json.dumps(curve, ensure_ascii=False).encode()
        if audio is not None:
            updates['speech.wav'] = audio.read_bytes()
            updates['OHJE.md'] += '''
## Audio2Face ja ääniraita

Tässä kopiossa motion.json sisältää valmiin puheliikkeen. Ohita vertailun vaihe 2.
Suorita 07_compare.py kohdan 3 mukaisesti ja tarkista sen tuottama raportti.
Tuo speech.wav Content Browseriin. Lisää tuotu ääni uuden Level Sequencen
ääniraidalle alkamaan ruudusta 0. Jakson kuvataajuus on 30 kuvaa sekunnissa.
Ääniraita lisätään käsin. Tarkista erityisesti huulisulut ja tauko lauseiden välissä.
'''.encode()
        digest = manifest['sha256']
        with zipfile.ZipFile(
            dest.with_suffix('.partial'), 'w', zipfile.ZIP_DEFLATED, compresslevel=2
        ) as z:
            for name in old.namelist():
                if name == 'manifest.json':
                    continue
                data = old.read(name)
                assert sha(data) == digest[name]
                if name not in updates:
                    z.writestr(name, data)
            for name, data in updates.items():
                z.writestr(name, data)
                digest[name] = sha(data)
            z.writestr('manifest.json', json.dumps(manifest, indent=2))
    with zipfile.ZipFile(dest.with_suffix('.partial')) as verify:
        assert set(verify.namelist()) == set(digest) | {'manifest.json'}
        for name, h in digest.items():
            assert sha(verify.read(name)) == h
        assert compile(verify.read('07_compare.py'), '07_compare.py', 'exec')
        assert len(frames) == len(json.loads(verify.read('motion.json'))['frames'])
    dest.with_suffix('.partial').replace(dest)
    print(
        'PASS',
        dest,
        len(digest),
        'entries',
        len(frames),
        'frames',
        len(channels),
        'mapped controls',
        dest.stat().st_size,
    )


if __name__ == '__main__':
    if len(sys.argv) not in (3, 5):
        raise SystemExit('bundle.py source.zip output.zip [motion.json speech.wav]')
    package(*map(Path, sys.argv[1:]))
