"""Use Studio's local, hash-checked Real-ESRGAN for reviewed head views."""

import sys
from pathlib import Path
from PIL import Image
from studio.enhance import Upscale

if __name__ == '__main__':
    folder = Path(sys.argv[1])
    model = Upscale()
    for path in sorted(folder.glob('*.png')):
        if path.stem.split('-')[0] not in {'right45', 'right90', 'left45', 'left90'}:
            continue
        with Image.open(path) as src:
            output = model.run(src.convert('RGB'), lambda *_: None, 512)
            if output.size != (1024, 1024):
                raise ValueError('Odottamaton resoluutio.')
        output.save(path)
