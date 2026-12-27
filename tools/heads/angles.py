"""Preview the same pose and camera selection used by the geometry worker."""

import json
import sys
from pathlib import Path

from tools.heads import observe


def estimate(d):
    return observe.main(d, preview=True)


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    try:
        answer = estimate(folder)
    except ValueError as exc:
        answer = dict(error=str(exc)[:180])
    (folder / 'angles.json').write_text(json.dumps(answer, allow_nan=False))
