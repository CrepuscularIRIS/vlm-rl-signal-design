import re,posixpath,subprocess
from pathlib import Path
g=['git','-C','USER_HOME/vlm-rl-signal-design']
names=set(subprocess.check_output(g+['ls-tree','-r','--name-only','bcaeb706991c218aa67b6685236b69a9fe669d21']).decode().splitlines())
for path in ['design/sg_hybrid_20261219/METHOD.zh.md','START_HERE.md','README.md']:
 f=Path(path).name
 t=Path(f).read_text()
 s=t if f=='METHOD.zh.md' else t[:t.index('\n\n',t.index('主比较固定分题型'))]
 assert not re.search(r'/(home|root|mnt)/|sk-[a-zA-Z0-9]{20,}|ghp_',s)
 assert not any(x.rstrip()!=x for x in s.splitlines())
 assert s.count('<details>')==s.count('</details>')==s.count('<summary>')
 links=re.findall(r'\]\(([^)]+)\)',s)
 for url in links:
  if url.startswith('#'): assert s.count(f'name="{url[1:]}"')==1,url
  elif '://' not in url:assert posixpath.normpath(posixpath.join(posixpath.dirname(path),url.split('#')[0])) in names,url
 tables=0;cols=0
 for line in s.splitlines():
  if line.startswith('|'):
   if not cols:cols=line.count('|');tables+=1
   assert cols==line.count('|'),line
  else: cols=0
 print(f,len(links),'links',tables,'tables',s.count('<details>'),'details',subprocess.check_output(g+['hash-object',str(Path(f).absolute())]).decode().strip())
