"""Keep a recoverable milestone outside the trainer's rolling-save directory."""
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile

work = Path(__file__).resolve().parent
step = int(sys.argv[1])
if step != 51:
    raise ValueError(step)
tag = (work / 'package/RUN_TAG').read_text().strip()
if tag != work.name or tag != 'evidence_trace8b_20261231_v1':
    raise ValueError(tag)
output = work.parents[1] / 'outputs' / ('grpo_fv1_' + tag)
source = output / 'ckpt' / f'global_step_{step}'
milestones = output / 'milestones'
milestones.mkdir(exist_ok=True)
dest = milestones / source.name

def validate(path):
    mark = json.loads((path / 'RECOVERABLE.json').read_text())
    if mark['step'] != step or mark['world'] != 4 or len(mark['files']) != 13:
        raise ValueError(path)
    for name, size in mark['files'].items():
        if not size or (path / name).stat().st_size != size or not zipfile.is_zipfile(path / name):
            raise ValueError(path / name)
    return mark

if not dest.exists():
    original = validate(source)
    with tempfile.TemporaryDirectory(dir=milestones) as tmp:
        staged = Path(tmp) / source.name
        shutil.copytree(source, staged, symlinks=True, copy_function=os.link)
        if validate(staged) != original:
            raise ValueError(staged)
        staged.rename(dest)
validate(dest)
print(dest)
