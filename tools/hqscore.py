"""Rank by facial proportions and profile consistency. Never accept a draft here."""
import json
import sys
import tempfile
from pathlib import Path

import cv2 as cv
import numpy as np
from tools.heads import observe


def proportions(fan):
    # Normalize the vertical landmark positions by nose bridge to chin distance.
    p = np.asarray(fan)[:, :2]
    h = max(1., p[8, 1] - p[27, 1])
    return (p[[30, 33, 51, 57, 8], 1] - p[27, 1]) / h


def outline(image, fan, yaw):
    # Measure the white-background contour at the lips relative to the nose and chin.
    if abs(yaw) < 70:
        return None
    y = np.rint(np.asarray(fan)[:, 1]).astype(int)
    mask = image.min(axis=2) < 210
    if yaw < 0:
        mask = mask[:, ::-1]
    h = y[8] - y[27]
    if h < 50 or not (2 <= y[30] < y[51] < y[57] < y[8] < len(mask)):
        return None
    x = mask.shape[1] - 1 - np.argmax(mask[:, ::-1], axis=1)
    def peak(a,b):
        return float(np.percentile(x[a:max(a+1,b)], 90))
    middle = (y[51]+y[57])//2
    nose = peak(y[30]-2,y[30]+3)
    chin = peak((y[57]+y[8])//2,y[8])
    upper = peak(y[51]-2,middle)
    lower = peak(middle,y[57]+2)
    if max(abs(upper-nose),abs(lower-chin)) > .47*h:
        return None
    return np.array([nose-upper,upper-lower,lower-chin])/h


def rank(d, views):
    with tempfile.TemporaryDirectory(dir=d) as tmp:
        work = Path(tmp)
        names = [f"{v['key']}-{v['candidate']}" for v in views]
        rows = []
        for name in ['front-input',*names]:
            (work/'capture.json').write_text(json.dumps({'photos':[{'image':name}]}))
            marks = []
            try:
                result = observe.main(work, preview=True, drafts=d, measurements=marks)
            except ValueError:
                rows.append(None)
                continue
            fan = marks[0]['fan']
            yaw = result['angles'][0]
            mask = cv.imread(str(work/'mask0.png'), cv.IMREAD_GRAYSCALE)
            height = max(1., (fan[8][1]-fan[27][1])*len(mask)/384)
            support = float(np.isin(mask,[12,13]).sum()/(height*height))
            rows.append((proportions(fan), outline(cv.imread(str(work/'view0.png')),fan,yaw), yaw, support))
    reference = rows[0]
    profiles = [r[1] for r in rows[1:] if r and r[1] is not None]
    center = np.median(profiles,axis=0) if profiles else None
    for v,r in zip(views,rows[1:],strict=True):
        target = 90 if v['key'].endswith('90') else 45
        cost = abs(abs(v['yaw'])-target)
        if r is None or reference is None or r[2]*v['yaw'] <= 0:
            v.update(warning='Tarkista kasvojen mittasuhteet',cost=round(cost+100,2))
            continue
        diff = abs(r[0]-reference[0])
        # Ratios report deviation from the input, not a probability of identity.
        nose = float(diff[:2].mean())
        lips = float(diff[2:4].mean())
        chin = float(abs((1-r[0][3])/(1-r[0][1]+1e-6) -
                         (1-reference[0][3])/(1-reference[0][1]+1e-6)))
        cost += 65*nose + 120*lips + 50*chin
        if r[1] is not None:
            gap = float(r[1][1])
            v['lipOffset'] = round(100*gap,2)
            cost += 130*float(abs(r[1]-center).mean()) + 240*max(0,abs(gap)-.035)
            if abs(gap) > .065:
                v['warning'] = 'Tarkista huulten ulkonema'
        elif target == 90:
            cost += 18
            v['warning'] = 'Tarkista profiilin ääriviiva'
        if r[3] < .002:
            cost += 12
            v['warning'] = 'Huulten tunnistus epävarma'
        if abs(abs(r[2])-target) > (15 if target==90 else 18):
            cost += 30
            v['warning'] = 'Tarkista kuvakulma'
        v.update(cost=round(cost,2), proportions=[round(float(t),4) for t in (lips,nose,chin)])
    return sorted(views,key=lambda v:(v['key'],v['cost']))


if __name__ == '__main__':
    d = Path(sys.argv[1])
    result = rank(d,json.loads((d/'views.json').read_text()))
    (d/'ranked.json').write_text(json.dumps(result,allow_nan=False))
