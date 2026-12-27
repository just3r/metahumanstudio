"""Export named, paired GUI samples to the independent C++ DCC verifier."""

from pathlib import Path
import runpy
import zipfile
import json
import sys


def write(path, dst):
    with zipfile.ZipFile(path) as src:
        data = json.loads(src.read('motion.json'))
    convert = runpy.run_path('unreal/07_compare.py')['controls']
    channels, missing = convert(data['frames'])
    assert not missing, missing
    count = len(data['frames'])
    names = []
    values = []
    for name, column in channels.items():
        if isinstance(column[0], tuple):
            for i, axis in enumerate(('tx', 'ty')):
                names.append(name + '.' + axis)
                values.append([v[i] for v in column])
        else:
            names.append(name + '.ty')
            values.append(column)
    out = [str(len(names)) + ' ' + str(count), ' '.join(names)]
    for row in zip(*values):
        out.append(' '.join(str(v) for v in row))
    Path(dst).write_text('\n'.join(out) + '\n')


if __name__ == '__main__':
    write(*sys.argv[1:])
