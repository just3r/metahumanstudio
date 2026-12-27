"""Refine the visible profile using an independent, dense z-buffer silhouette."""

import numpy as np
from tools.phase3.fixture import portrait_fixture
from tools.phase3.fit import (
    D,
    REF,
    SIDE,
    PIVOT,
    project,
    rot,
    silhouette,
    geo,
    sample,
    json,
    targets,
    time,
    write_obj,
)


def surface(v, c, tri, size, rows):
    n = size * 5
    pos = np.c_[project(v, c) * 5, (v - PIVOT) @ rot(c)[2]]
    dep, _ = geo.raster(pos, tri, n)
    x = n - 1 - np.argmax(dep[rows * 5, ::-1] > -100, axis=1)
    depth = dep[rows * 5, x]
    xy = np.c_[x / 5, rows]
    p = np.c_[(xy - c[4:]) * (1 - depth[:, None] / 135) / [c[3], -c[3]], depth] @ rot(c) + PIVOT
    return p, x / 5


def main():
    fixture = portrait_fixture()
    rows = np.arange(*fixture['refinement'])
    t = time.monotonic()
    data = np.load(D / 'fitted.npz')
    v = data['v']
    a = v.copy()
    _, _, _, _, tri, _ = geo.validate(REF)
    cams = data['cams']
    y = np.linspace(-4.2, 12, 24)

    def design(v):
        return (
            np.exp(-0.5 * ((v[:, 1, None] - y) / 0.84) ** 2)
            * np.exp(-0.5 * (v[:, 0, None] / 1.36) ** 2)
            * np.clip((v[:, 2:] - 6) / 2, 0, 1)
        )

    B = design(v)
    coeff = np.zeros(len(y))
    for it in range(5):
        blocks = []
        goals = []
        for i in SIDE:
            c = cams[i]
            pts, x = surface(a, c, tri, fixture['panels'][i][2], rows)
            # Subpixel target at the centre of the antialiased edge.
            e = silhouette(i)[rows, 0] + 0.15 - x
            weight = 1 / np.sqrt(1 + np.gradient(x) ** 2)
            blocks.append(design(pts) * weight[:, None])
            goals.append(weight * e / c[3])
        A = np.vstack(blocks)
        b = np.hstack(goals)
        coeff += 0.65 * np.linalg.solve(A.T @ A + 4 * np.eye(len(y)), A.T @ b - 4 * coeff)
        a[:, 2] = v[:, 2] + B @ coeff
    # Helix and lobe landmarks measured separately. Both profiles expose the same ear.
    ea = np.asarray(fixture['earAnchors'])
    marks = np.asarray(fixture['earMarks'])
    e = np.stack([(mark - project(ea, c)) / c[3] for mark, c in zip(marks, cams)])
    # Limit ear corrections to avoid moving occluded cartilage based on hair.
    high = np.clip((a[:, 1] - 2) / 6, 0, 1)
    radius = np.exp(
        -0.5
        * (
            ((abs(a[:, 0]) - 8.3) / 2.2) ** 2
            + ((a[:, 1] - 5.5) / 4.3) ** 2
            + ((a[:, 2] + 1.8) / 3) ** 2
        )
    )
    a[:, 1] -= radius * np.clip(
        np.median(e[:, :, 1], axis=0)[2] * (1 - high) + np.median(e[:, :, 1], axis=0)[1] * high,
        0,
        1.12,
    )
    a[:, 2] += radius * np.clip(np.median(e[SIDE, :, 0]), 0, 0.89)
    a[:, 0] -= np.sign(a[:, 0]) * radius * np.clip(np.median(e[:2, :, 0]), 0, 0.42)
    # Smooth, shallow correction of orbital aperture. Do not edit the eyeballs.
    lid = np.exp(
        -0.5
        * (
            ((abs(a[:, 0]) - 3.32) / 0.92) ** 2
            + ((a[:, 1] - 6.96) / 0.77) ** 2
            + ((a[:, 2] - 7.95) / 0.86) ** 2
        )
    )
    a[:, 1] -= 0.14 * lid * (a[:, 1] - 6.93)
    pts = data['points'] + sample(v, data['points'])(a - v)
    r = json.loads((D / 'scores.json').read_text())
    px = []
    for c, (uv, w) in zip(cams, targets()):
        px.append(float(np.average(np.linalg.norm(project(pts, c) - uv, axis=1), weights=w * w)))

    def area(x):
        l, m, u = x[tri].transpose(1, 0, 2)
        return np.cross(m - l, u - l)

    pre = area(np.load(D / 'before.npz')['v'])
    post = area(a)
    check = np.sum(pre * post, axis=1)
    assert check.min() > 0
    write_obj(a, D / 'refined')
    np.savez(D / 'refined.npz', v=a, points=pts, cams=cams)
    r['refined'] = dict(
        px=px,
        score=np.mean(np.array(px) / [2, 1, 1, 1, 1, 1]),
        max_bridge_mm=10 * abs(B @ coeff).max(),
        min_area_ratio=(check / (pre**2).sum(1)).min(),
        flips=int((check < 0).sum()),
        elapsed=time.monotonic() - t,
    )
    print(r['refined'])
    (D / 'scores.json').write_text(json.dumps(r, indent=2))


if __name__ == '__main__':
    main()
