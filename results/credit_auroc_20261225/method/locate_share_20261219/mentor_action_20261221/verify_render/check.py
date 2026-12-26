import re,sys,subprocess,json
from pathlib import Path
from bs4 import BeautifulSoup
repo="CrepuscularIRIS/vlm-rl-signal-design"
for n in ('README.md','EVIDENCE.zh.md'):
    path=Path('design/action_gold_20261221')/n
    src=path.read_text()
    if len(sys.argv)==1:
        html=subprocess.check_output(['gh','api','markdown','--input','-'],input=json.dumps(dict(text=src,mode='gfm',context=repo)).encode())
    else:
        html=subprocess.check_output(['gh','api','-H','Accept: application/vnd.github.html+json',f'repos/{repo}/contents/{path}?ref={sys.argv[1]}'])
    (Path('verify_render')/(n+'.new.html')).write_bytes(html)
    soup=BeautifulSoup(html,'html.parser')
    want=re.findall(r'```math\n(.*?)\n```',src,re.S)
    got=[re.sub(r'^\$\$|\$\$$','',el.get_text().strip()).strip() for el in soup.select('math-renderer')]
    print(n,len(want),len(got),len(soup.select('table')), [a.get('id') for a in soup.select('a[name]')])
    if want!=got: print(want,got)
    assert want==got
    for el in soup.select('math-renderer'): el.decompose()
    assert '$' not in soup.text and 'math' not in (x.get('lang') for x in soup.select('pre'))
