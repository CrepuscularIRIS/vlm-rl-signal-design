from pathlib import Path
from bs4 import BeautifulSoup
import sys,re,json,subprocess,posixpath
d='results/credit_16_51_20261221/REPORT.zh.md'
repo='CrepuscularIRIS/vlm-rl-signal-design'
src=Path(d).read_text()
assert not re.search(r'请教|导师|您|老师|HOME_ROOT/|ROOT_ROOT/|@icml|\$|\x00',src)
paths=set(Path('verify_render/public_paths.txt').read_text().splitlines())|{d}
for p in [d,'README.md','START_HERE.md']:
 t=Path(p).read_text()
 if p!=d:t=t.split('**2026-12-21 · [逐刀')[0]
 for url in re.findall(r'\]\(([^)]+)\)',t):
  f,_,anchor=url.partition('#')
  name=posixpath.normpath(posixpath.join(posixpath.dirname(p),f)) if f else p
  assert name in paths,(name,url)
  if anchor:assert name==d and f'name="{anchor}"' in src
if len(sys.argv)>1:
 html=subprocess.check_output(['gh','api','-H','Accept: application/vnd.github.html+json',f'repos/{repo}/contents/{d}?ref={sys.argv[1]}'])
else:
 html=subprocess.check_output(['gh','api','markdown','--input','-'],input=json.dumps(dict(text=src,mode='gfm',context=repo)).encode())
soup=BeautifulSoup(html,'html.parser')
counts=[]
for table in soup.select('table'):
 n=len(table.select('th'))
 rows=table.select('tbody tr')
 assert all(len(r.select('td'))==n for r in rows)
 counts.append((len(rows),n))
print(counts,[a.get('name') for a in soup.select('a[name]')])
assert counts==[(2,6),(9,3),(7,9),(9,9),(5,9),(9,7),(18,6),(4,6),(7,9),(5,3),(7,7),(7,2),(9,9),(2,7)]
assert len(soup.select('details'))==3 and len(soup.select('img'))==1 and len(soup.select('a[name]'))==6
print("Links, anchors, image, disclosure sections, tables OK")
