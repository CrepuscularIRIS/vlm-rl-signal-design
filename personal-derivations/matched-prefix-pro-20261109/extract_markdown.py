"""Convert archived rendered reply HTML to Markdown without executing page code.
Canonical TeX comes from data-math-source, retained alongside the full original HTML.
"""
from pathlib import Path
from bs4 import BeautifulSoup, NavigableString
import json,re,shutil,hashlib
BASE=Path(__file__).resolve().parent

def render(e):
    if isinstance(e,NavigableString):return str(e)
    name=e.name
    if name in ('button','script','style','svg'):return ''
    if name=='table':
        rows=[]
        for tr in e.find_all('tr'):
            cells=[]
            for c in tr.find_all(['th','td'],recursive=False):
                value=re.sub(r'\s*\n\s*','<br>',render_children(c).strip())
                cells.append(re.sub(r'(?<!\\)\|',r'\\|',value))
            if cells:rows.append(cells)
        if not rows:return ''
        n=max(map(len,rows));rows=[x+['']*(n-len(x)) for x in rows]
        lines=['| '+' | '.join(rows[0])+' |','| '+' | '.join(['---']*n)+' |']
        lines+=['| '+' | '.join(x)+' |' for x in rows[1:]]
        return '\n\n'+'\n'.join(lines)+'\n\n'
    if name in ('ul','ol'):
        lines=[]
        for i,li in enumerate(e.find_all('li',recursive=False),1):
            v=render_children(li).strip();marker=f'{i}. ' if name=='ol' else '- '
            lines.append(marker+v.replace('\n','\n  '))
        return '\n\n'+'\n'.join(lines)+'\n\n'
    if name=='pre':
        c=e.find('code');return '\n\n```\n'+(c or e).get_text().strip('\n')+'\n```\n\n'
    text=render_children(e)
    if name=='a':
        href=e.get('href','');return f'[{text}]({href})' if href else text
    if name in ('strong','b'):return '**'+text+'**'
    if name in ('em','i'):return '*'+text+'*'
    if name=='code':
        return '\n\n```\n'+text.strip('\n')+'\n```\n\n' if '\n' in text else '`'+text+'`'
    if name in ('h1','h2','h3','h4','h5','h6'):return '\n\n'+'#'*int(name[1])+' '+text.strip()+'\n\n'
    if name=='blockquote':return '\n\n'+ '\n'.join('> '+x for x in text.strip().splitlines())+'\n\n'
    if name=='br':return '\n'
    if name=='hr':return '\n\n---\n\n'
    if name=='p':return '\n\n'+text.strip()+'\n\n'
    if name=='div' and e.find(['p','pre','table','ul','ol','h1','h2','h3']):return '\n\n'+text+'\n\n'
    return text

def render_children(e):return ''.join(render(x) for x in e.children)

receipts=[]
for stem in ('01-rollout','02-restart','03-nested-credit'):
    html=(BASE/(stem+'.response.html')).read_text()
    assert '[Truncated]' not in html
    s=BeautifulSoup(html,'html.parser');math_nodes=s.select('[data-math-source]');nmath=len(math_nodes)
    for e in math_nodes:
        src=e['data-math-source'];display=e.get('data-math-display')=='true'
        e.replace_with(NavigableString('\n\n$$\n'+src+'\n$$\n\n' if display else '$'+src+'$'))
    md=re.sub(r'\n{3,}','\n\n',render_children(s)).strip()+'\n'
    md=md.replace('Plain text\n\n```','```')
    assert len(md)>5000
    (BASE/(stem+'.response.md')).write_text(md)
    page=json.loads((BASE/(stem+'.page.json')).read_text());page.pop('html',None);page['full_html_path']=stem+'.response.html';page['html_characters']=len(html);page['markdown_method']='Rendered DOM to Markdown; canonical TeX from data-math-source. Browser Copy returned empty; full HTML, visible text and links retained.';(BASE/(stem+'.page.json')).write_text(json.dumps(page,ensure_ascii=False,indent=2)+'\n')
    receipts.append({'id':stem,'markdown_chars':len(md),'html_chars':len(html),'math_expressions':nmath,'html_sha256':hashlib.sha256(html.encode()).hexdigest(),'markdown_sha256':hashlib.sha256(md.encode()).hexdigest(),'tail':md[-100:]})
for source,target in [('look_stop_classical_report_zh.pdf','01-rollout.report.pdf'),('agentic_vlm_classical_modeling_report.docx','02-restart.report.docx'),('crop_credit_theory_report_zh.docx','03-nested-credit.report.docx')]:
    f=Path('[private-home]/Downloads')/source;assert f.exists();shutil.copy2(f,BASE/target)
(BASE/'EXTRACTION.json').write_text(json.dumps(receipts,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(receipts,ensure_ascii=False,indent=2))
