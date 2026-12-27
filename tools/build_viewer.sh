#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
dest=${1:-static}
node_modules/.bin/esbuild frontend/offline.js --bundle --format=iife --minify --outfile="$dest/viewer.js"
python3 - "$dest" <<'PY'
import sys,zipfile
from pathlib import Path
dest=Path(sys.argv[1])
viewer=dest/'viewer.js'
js=viewer.read_text().replace('</script',r'<\/script')
license=Path('node_modules/three/LICENSE').read_text()
(dest/'viewer.html').write_text(Path('frontend/offline.html').read_text().replace('@@SCRIPT@@',js).replace('@@LICENSE@@',license))
viewer.unlink()
with zipfile.ZipFile(dest/'MetaHuman-Local.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in Path('local').iterdir():z.write(f,f.name)
PY
