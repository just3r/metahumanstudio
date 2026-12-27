"""Private annotations for the offline six-view benchmark. Never needed by live jobs."""

import json
from pathlib import Path

import numpy as np


def portrait_fixture():
    path = Path('.fixtures/portrait.json')
    if not path.is_file():
        raise FileNotFoundError(f'Kuuden näkymän vertailu tarvitsee paikallisen tiedoston {path}.')
    data = json.loads(path.read_text())
    panels = np.asarray(data['panels'])
    if panels.shape != (6, 6) or panels.dtype.kind not in 'iu':
        raise ValueError('Expected six [x, y, size, cx, cy, span] panels')
    if (panels[:, :2] < 0).any() or (panels[:, [2, 5]] <= 0).any():
        raise ValueError('Invalid panel bounds')
    reference = np.asarray(data['reference'])
    if reference.shape != (68, 2) or reference.dtype.kind not in 'iu':
        raise ValueError('Expected 68 integer reference points')
    if (reference < 0).any() or (reference >= 800).any():
        raise ValueError('Reference point outside the projection')
    for key, shape in [('earAnchors', (4, 3)), ('earMarks', (6, 4, 2)), ('yaw', (6,))]:
        points = np.asarray(data[key])
        if points.shape != shape or points.dtype.kind not in 'iuf' or not np.isfinite(points).all():
            raise ValueError(f'Invalid {key}')
    for i in (3, 5):
        size = panels[i, 2]
        heights = np.asarray(data['profiles'][str(i)])
        if heights.shape != (21,) or heights.dtype.kind not in 'iu':
            raise ValueError('Expected 21 integer profile heights')
        if (heights < 0).any() or (heights >= size).any() or (np.diff(heights) <= 0).any():
            raise ValueError('Invalid profile heights')
        for key in ('refinement', 'comparison'):
            start, stop = data[key]
            if not (type(start) is type(stop) is int and 0 <= start < stop <= size):
                raise ValueError(f'Invalid {key} rows')
    return data
