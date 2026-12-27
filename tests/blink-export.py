"""Measure the actual linear blink targets embedded in a downloaded GLB."""

import json
import struct
import sys
from pathlib import Path
import numpy as np
from studio.geometry import raster


def check(path):
    data = path.read_bytes()
    length = struct.unpack_from('<I', data, 12)[0]
    doc = json.loads(data[20 : 20 + length])
    mesh = doc['meshes'][0]
    names = mesh['extras']['targetNames']
    assert len(names) == 51
    head = mesh['primitives'][0]

    def attr(key):
        acc = doc['accessors'][key]
        view = doc['bufferViews'][acc['bufferView']]
        n = 3 if acc['type'] == 'VEC3' else 1
        dtype = {5123: '<u2', 5125: '<u4', 5126: '<f4'}[acc['componentType']]
        start = 28 + length + view.get('byteOffset', 0) + acc.get('byteOffset', 0)
        return np.frombuffer(data, dtype=dtype, count=acc['count'] * n, offset=start).reshape(-1, 3)

    v = attr(head['attributes']['POSITION']).astype(float) * 100
    tri = attr(head['indices']).astype(np.int32)

    def normals(x):
        a, b, c = x[tri].transpose(1, 0, 2)
        return np.cross(b - a, c - a)

    rest = normals(v)
    area = (rest**2).sum(1)
    for i, side in [(4, 'Left'), (5, 'Right')]:
        shape = attr(head['targets'][names.index('eyeBlink' + side)]['POSITION']) * 100
        assert np.isfinite(shape).all()
        cornea = mesh['primitives'][i]
        globe = attr(cornea['attributes']['POSITION']) * 100
        index = attr(cornea['indices']).astype(np.int32)
        center = (globe.max(0) + globe.min(0)) / 2
        minimum = min(
            float(np.min((normals(v + t * shape) * rest).sum(1) / area))
            for t in np.linspace(0, 1, 21)
        )
        assert minimum > 0.09, minimum
        for angle in [0, -33, 33]:
            a = np.deg2rad(angle)
            rotation = np.array([[np.cos(a), 0, np.sin(a)], [0, -1, 0], [-np.sin(a), 0, np.cos(a)]])

            def depth(mesh, faces):
                p = (mesh - center) @ rotation.T
                p[:, :2] = p[:, :2] * 107 + 192
                return raster(p, faces, 384)[0]

            shell = depth(globe, index)
            visible = [
                int(np.sum(shell > depth(v + t * shape, tri) + 0.0001))
                for t in [0, 0.25, 0.5, 0.75, 1]
            ]
            print(side, angle, 'min signed area', round(minimum, 4), 'visible cornea', visible)
            assert all(a > b for a, b in zip(visible, visible[1:]))
            assert visible[-1] == 0
    print('PASS', path)


if __name__ == '__main__':
    for name in sys.argv[1:]:
        check(Path(name))
