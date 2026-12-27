import json
from pathlib import Path
import runpy

import pytest
from studio import export

SCRIPT = Path('unreal/07_compare.py')
compare = runpy.run_path(str(SCRIPT))


def test_comparison():
    assert SCRIPT.name in export.SCRIPTS
    frames = [{}, dict(mouthSmileLeft=.58, cheekSquintLeft=.23, jawOpen=.35,
                       eyeLookInRight=.4, eyeLookOutLeft=.4, eyeBlinkLeft=1),
              dict(cheekPuff=.36, mouthRollUpper=.15)]
    channels, missing = compare['controls'](frames)
    assert missing == []
    assert channels['CTRL_L_mouth_lipsRollU'][2] == .15
    assert channels['CTRL_L_mouth_cornerPull'] == [0,.58,0]
    assert channels['CTRL_L_eye_cheekRaise'] == [0,.23,0]
    assert channels['CTRL_C_jaw'][1] == (0,.35)
    assert channels['CTRL_L_eye'][1] == channels['CTRL_R_eye'][1] == (.4,0)
    assert channels['CTRL_L_eye_blink'][1] == 1
    assert 'CTRL_R_eye_blink' not in channels


@pytest.mark.parametrize('bad', [1.01, -1, None, 'pose', [], True, float('nan')])
def test_invalid_curve(tmp_path, bad):
    path = tmp_path / 'motion.json'
    clip = dict(format='studio.motion.v1',fps=30,job='x',frames=[{}, {'jawOpen':bad}])
    path.write_text(json.dumps(clip))
    with pytest.raises(ValueError):
        compare['read_clip'](path, 'x')
    clip['frames'][1]['jawOpen']=.1
    path.write_text(json.dumps(clip))
    assert compare['read_clip'](path,'x') == clip['frames']
    with pytest.raises(ValueError):
        compare['read_clip'](path,'other')
