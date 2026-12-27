"""Constrain uncertain lip depth only when the side views are inferred."""
import numpy as np
from studio import geometry
from tools.phase3.fit import OFFSET
from tools.phase3.live import anchors


def constrain(v, tri, obs, cameras, records, stress=()):
    from tools.heads.solve import areas, project
    from tools.heads.precision import ratios

    originals = [i for i, row in enumerate(records) if not row.get('synthetic')]
    if not originals or len(originals) == len(records) or any(
        abs(records[i]['pose'][0]) > 25 for i in originals
    ):
        return v, None
    marks = anchors(v)
    template = anchors(geometry.template()[0] - OFFSET)
    def gap(p):
        return float(p[51,2] - p[57,2])
    def error(p):
        values = []
        for i in originals:
            uv, w = obs[i]
            residual = np.linalg.norm(project(p,cameras[i])-uv, axis=1)[48:60]
            values.append(np.average(residual,weights=w[48:60]**2))
        return float(np.mean(values))
    before = error(marks)
    def protrusion(q, p):
        # Use the actual external surface, including Cupid's bow, not just landmarks.
        mid = p[[62, 66]].mean(0)
        x, y, z = (q - mid).T
        central = abs(x) < .6
        upper = central & (y > 0) & (y < p[51, 1] - mid[1] + .3)
        lower = central & (y < 0) & (y > p[57, 1] - mid[1] - .3)
        if not upper.any() or not lower.any():
            return None
        return float(z[upper].max() - z[lower].max())

    peak = protrusion(v, marks)
    neutral = protrusion(geometry.template()[0] - OFFSET, template)
    if peak is None or neutral is None:
        return v, None
    # Soft visual prior for unsupported profiles. This is not a measured anatomy.
    limit = .55 * neutral
    report = dict(beforeMm=10*gap(marks), referenceMm=10*gap(template),
                  afterMm=10*gap(marks), shiftMm=0., frontBeforePx=before, frontAfterPx=before,
                  contourBeforeMm=10*peak, contourAfterMm=10*peak, contourTargetMm=10*limit)
    excess = min(peak - limit, gap(marks) - .5 * gap(template))
    if excess <= .025:
        return v, report
    center = marks[[62, 66]].mean(0)
    x,y,z = (v-center).T
    span = max(.5, (marks[51,1]-marks[57,1])*.5)
    def smooth(t):
        t = np.clip(t,0,1)
        return t*t*(3-2*t)
    # A continuous field across both lip rims keeps their contact intact.
    falloff = smooth((3.0-abs(x))/2.1)*smooth((1.82-abs(y/span))/.80)*smooth((z+2.3)/1.4)
    shift = -min(.26,excess)*falloff*(smooth(.5+y/span*.85)-.40)
    ref = areas(v,tri)
    for scale in (1.,.75,.5,.25):
        q = v.copy()
        q[:,2] += scale*shift
        ratio = float(ratios(ref,areas(q,tri)).min())
        if ratio < .65 or any(ratios(a,areas(q+delta,tri)).min()<.55 for delta,a in stress):
            continue
        p = anchors(q)
        after = error(p)
        changed = protrusion(q, p)
        if changed is None or not limit-.01 <= changed < peak:
            continue
        if after > before+.12 or not .5*gap(template)-.005 <= gap(p) < gap(marks):
            continue
        report.update(contourAfterMm=10*changed, afterMm=10*gap(p), shiftMm=float(np.max(abs(shift))*scale*10),
                      frontAfterPx=after, minAreaRatio=ratio)
        return q,report
    return v,report
