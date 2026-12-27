"""Render the actual projected surfaces with and without the refinement."""

from tools.phase3.fixture import portrait_fixture
from tools.phase3.fit import D, REF, targets, project, PIVOT, rot, silhouette, SIDE
from studio import geometry as geo
from PIL import Image, ImageDraw
import numpy as np
import json


def compare():
    out = D / 'compare'
    out.mkdir(exist_ok=True)
    metrics = []
    rows = slice(*portrait_fixture()['comparison'])
    for name in ['before', 'fitted', 'refined']:
        data = np.load(D / f'{name}.npz')
        v = data['v']
        _, n, _, _, tri, _ = geo.validate(REF if name == 'before' else D / name / 'head.obj')
        ao = geo.ambient(v, n, tri)
        for i, ((uv, w), c) in enumerate(zip(targets(), data['cams'])):
            src = Image.open(D / f'source{i}.png')
            size = src.width * 3
            source = src.resize((size, size), Image.Resampling.LANCZOS)
            pos = np.c_[project(v, c) * 3, (v - PIVOT) @ rot(c)[2]]
            light = (0.25 + 0.68 * np.clip((n @ rot(c).T) @ [-0.3, 0.57, 0.71], 0, 1)) * ao
            dep, g = geo.raster(pos, tri, size, light)
            rgb = np.where(
                (dep > -100)[:, :, None], np.sqrt(g[:, :, None]) * [232, 225, 222], [58, 63, 70]
            )
            gray = Image.fromarray(np.uint8(rgb.clip(0, 255)))
            pred = project(data['points'], c)
            annotated = source.copy()
            draw = ImageDraw.Draw(annotated)
            use = w > 0.42
            for a, b in zip(uv[use], pred[use]):
                draw.line([tuple(a * 3), tuple(b * 3)], fill=(255, 209, 111), width=2)
                for (x, y), color in zip([a * 3, b * 3], ['#fff1c1', '#08c6cf']):
                    draw.ellipse([x - 3, y - 3, x + 3, y + 3], color)
            score = {}
            for region, j in dict(
                eyes=slice(36, 48), mouth=slice(48, 60), nose=slice(30, 36), chin=[8]
            ).items():
                score[region] = round(
                    float(np.average(np.linalg.norm(pred[j] - uv[j], axis=1), weights=w[j] ** 2)), 3
                )
            if i in SIDE:
                xy = silhouette(i)[rows]
                predx = (size - 1 - np.argmax(dep[xy[:, 1] * 3, ::-1] > -100, axis=1)) / 3
                draw.line([tuple(p * 3) for p in np.c_[predx, xy[:, 1]]], fill='#1affda', width=2)
                score['profile'] = round(float(np.mean(abs(predx - xy[:, 0]))), 3)
            metrics.append(dict(name=name, i=i, **score))
            for file, img in [('source', source), (name, gray), (name + '-points', annotated)]:
                img.resize((768, 768), Image.Resampling.LANCZOS).save(
                    out / f'{file}-{i}.webp', quality=93
                )
    (D / 'regions.json').write_text(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    compare()
