import numpy as np
from studio import geometry as geo
from tools.heads.face_surface import observe
from tools.phase3.fit import OFFSET, PIVOT
from tools.heads.solve import project


def test_reject_hair_and_missing_depth():
    v, _, _, _, tri, _ = geo.validate(geo.DATA / 'template.obj')
    v -= OFFSET
    cam = np.array([0, 0, 0, 12, 192, 192, 1600, 192, 192], float)
    z = geo.raster(np.c_[project(v, cam), (v - PIVOT)[:, 2]], tri, 384)[0]
    depth = 1 - z * 12 / 1600
    K = np.diag([1600, 1600, 1.0])
    conf = np.ones_like(depth)
    mask = np.full(depth.shape, 17, dtype=np.uint8)
    assert observe(v, tri, cam, depth, conf, K, mask) is None
    mask[:] = 1
    assert observe(v, tri, cam, 0 * depth, conf, K, mask) is None
    mask[295:] = 14
    axis, r, w, info = observe(v, tri, cam, depth, conf, K, mask)
    assert info['points'] > 1000 and info['neck'] > 0 and info['medianMm'] < 1
    assert np.isfinite(w).all()


def test_neck_shadow_excludes_face_and_gutter():
    import subprocess

    subprocess.run(
        [
            '.phase3-venv/bin/python',
            '-B',
            '-c',
            """
import numpy as np
from tools.heads.neck_skin import remove_shadows
y,x=np.mgrid[4:-14:300j,-6:6:300j].astype('f')
rgb=np.full((300,300,3),145,'f')
rgb[(y>-7)&(y<-6)]=92
rgb[y>0]=60
mask=x>-5
before=rgb.copy()
r=remove_shadows(rgb,(x,y,x*0+3),mask)
assert r['pixels']>200 and r['after']>r['before']+15
assert rgb[175,150,0]>130
same=(y>0)|(y<-12)|(~mask)
np.testing.assert_array_equal(rgb[same],before[same])
""",
        ],
        check=True,
    )
