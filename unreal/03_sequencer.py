from pathlib import Path
import runpy

runpy.run_path(str(Path(__file__).with_name('studio_ue.py')))['run']('sequence')
