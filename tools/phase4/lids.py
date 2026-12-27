"""Extract the two complete pairs of TOPOS lid margins from quad connectivity.
Only topology is cached. No distances or proportions from any reference head."""

from pathlib import Path
import json
import numpy as np
from studio import geometry, skin


def trace(begin, following):
    chain = [begin, following]
    while len(chain) < 60:
        a, b = chain[-2:]
        (c,) = [j for j in adjacent[b] if j != a and len(adjacent[j] & adjacent[a]) == 1]
        chain.append(c)
    assert len(set(chain)) == 60 and begin in adjacent[chain[-1]]
    return chain


def parallel(src, first):
    result = [first]
    for i in range(1, len(src)):
        (k,) = (adjacent[src[i]] & adjacent[result[-1]]) - {src[i - 1]}
        result.append(k)
    assert result[0] in adjacent[result[-1]] and len(set(result)) == len(src)
    return result


def across(prev, ring):
    result = []
    for i, j in enumerate(ring):
        (k,) = adjacent[j] - {prev[i], ring[i - 1], ring[(i + 1) % len(ring)]}
        result.append(k)
    return result


def lids(start, next_, front, back):
    r = trace(start, next_)
    out, inside = parallel(r, front), parallel(r, back)
    # From medial to lateral canthus in both directions. No distance cutoff.
    rings = [across(r, inside), inside, r, out, across(r, out)]
    return [mapping[np.roll(ring, -43)].tolist() for ring in rings]


v, _, corners, *_ = geometry.template()
mapping = np.unique(skin.layout()[0], return_index=True)[1]
adjacent = [set() for _ in v]
for f in corners[:, :, 0]:
    for i, j in zip(f, np.roll(f, 1)):
        adjacent[i].add(j)
        adjacent[j].add(i)

result = dict(Left=lids(3983, 7704, 7713, 7705), Right=lids(912, 13683, 13690, 13682))
Path('tools/heads/rims.json').write_text(json.dumps(result, separators=(',', ':')) + '\n')


def lip(center, a, b):
    # Separate paths even where the vermilion borders touch.
    def walk(neighbour):
        line = [center, neighbour]
        while len(line) < 24:
            first, last = line[-2:]
            (following,) = [
                j for j in adjacent[last] if j != first and len(adjacent[j] & adjacent[first]) == 1
            ]
            line.append(following)
        return line

    return mapping[walk(a)[:0:-1] + walk(b)].tolist()


mouth = dict(upper=lip(12411, 18186, 21199), lower=lip(12689, 18319, 21332))
Path('frontend/face/lips.json').write_text(json.dumps(mouth, separators=(',', ':')) + '\n')
