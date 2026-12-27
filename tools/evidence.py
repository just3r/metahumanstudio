"""Numerical cross-check of real runs, no fitted correction of the outputs."""

import json
import numpy as np
from studio.geometry import read_obj, sha, template, ROOT

r = ROOT / 'reports'
selected = json.loads((r / 'selected.json').read_text())
other = json.loads((r / 'live.json').read_text())
directory = ROOT / 'state/jobs' / selected['id']
v = [read_obj(directory / str(i) / 'head.obj')[0] for i in range(4)]
example = read_obj(ROOT / 'state/jobs' / other['id'] / '0/head.obj')[0]
ref = template()[0]
region = (ref[:, 2] > 5) & (ref[:, 1] > 163) & (ref[:, 1] < 179) & (np.abs(ref[:, 0]) < 7)


def measure(x, y):
    # Compare distances within face, also independent of any global shift.
    a, b = x[region], y[region]
    d = np.linalg.norm(a - b, axis=-1) * 10
    widths = lambda p: np.linalg.norm(p - np.roll(p, 23, axis=0), axis=-1)
    return dict(
        mean_mm=d.mean(),
        max_mm=d.max(),
        mean_pair_distance_change_mm=np.abs(widths(a) - widths(b)).mean() * 10,
    )


stats = dict(
    region=int(region.sum()),
    different_inputs_seed0=measure(v[0], example),
    different_seeds=[measure(v[0], x) for x in v[1:]],
    template_vs_selected=measure(ref, v[selected['selected']]),
    fp32_vs_bf16_seed0=measure(
        read_obj(r / 'first/preview/head.obj')[0], read_obj(r / 'bench/0/head.obj')[0]
    ),
    wall_to_last_preview_s=(directory / '3/done.json').stat().st_mtime - selected['created'],
    original=sha(ROOT / 'state/images' / selected['image'] / 'original'),
    source_crop=sha(directory / 'input.png'),
)
assert stats['different_inputs_seed0']['mean_pair_distance_change_mm'] > 0.1
assert all(m['mean_mm'] > 0 for m in stats['different_seeds'])
print(json.dumps(stats, indent=2))
