#!/bin/bash
set -euo pipefail
umask 077
source "$(dirname "$0")/../env.sh"
if systemctl --user is-active --quiet metahuman-studio.service; then
  echo 'Pysäytä Studio ennen tilannekuvaa.' >&2
  exit 1
fi
root="$ROOT/.backups/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$root"
tar -cf "$root/state.tar" --exclude=state/cache state
tar -cf "$root/source.tar" --exclude=__pycache__ --exclude='*.so' \
   studio frontend static tests tools unreal local local.sh models.tsv models.sha256 sources.lock requirements.lock texture.lock.json texture-requirements.lock phase3-requirements.lock \
   package*.json blender.sha256 env.sh studio.sh README.md .gitignore .gitattributes .env.example
(
  cd "$root"
  sha256sum state.tar source.tar > SHA256SUMS
  mkdir restore
  tar -xf state.tar -C restore
  tar -xf source.tar -C restore
  python3 - <<'PY'
import sqlite3,hashlib
from pathlib import Path
p=Path('restore/state')
db=sqlite3.connect(p/'studio.db')
assert db.execute('pragma integrity_check').fetchone()==('ok',)
for job,seed,digest,eid in db.execute('select job,seed,sha,id from exports'):
    d=p/'jobs'/job/str(seed)
    assert hashlib.sha256((d/'head.obj').read_bytes()).hexdigest()==digest
    assert (d/(eid+'.zip')).is_file()
for tid, in (db.execute("select id from textures where status='done'") if db.execute("SELECT name FROM sqlite_master WHERE name='textures'").fetchone() else []):
    import json
    d=p/'textures'/tid
    info=json.loads((d/'result.json').read_text())
    if (d/'face.json').is_file():
        f=json.loads((d/'face.json').read_text())
        assert hashlib.sha256((d/'face.png').read_bytes()).hexdigest()==f['face_sha256']
        assert f['raw_sha256']==info['colors']['raw_sha256']
    for name in ('raw','base'):
        assert hashlib.sha256((d/(name+'.png')).read_bytes()).hexdigest()==info['colors'][name+'_sha256']
print('PASS',db.execute('select count(*) from jobs').fetchone()[0],'työtä')
PY
  sha256sum -c SHA256SUMS
  rm -r -- restore
)
echo "$root"
