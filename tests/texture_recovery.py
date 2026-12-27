"""Inject disk corruption into a NEW queued task on the acceptance copy only."""

from studio import jobs, textures
import os
from pathlib import Path

assert jobs.STATE == Path('.candidate/state').resolve()
with jobs.db() as c:
    assert c.execute("SELECT id FROM textures WHERE status='running'").fetchone()
tid = textures.enqueue(os.environ['JOB'], 2, 42, 50)
(textures.folder(tid) / 'input.png').write_bytes(b'invalid')
Path('reports/texture/broken-id').write_text(tid)
print('Test job', tid)
