from pathlib import Path
import re
for f in Path().glob('*.zh.md'):
 for p in re.findall(r'\]\(([^)]+)\)',f.read_text()):
    if not p.startswith('http') and not Path(p.split('#')[0]).exists():print(f,p)
