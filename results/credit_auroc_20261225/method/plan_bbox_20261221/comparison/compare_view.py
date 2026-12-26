import json,csv,html
from pathlib import Path
from PIL import Image
L=Path(__file__).resolve().parent
def data(p):return list(csv.DictReader((L/p).open()))
cases=data('cases.csv')
b={x['uid']:x for x in data('../pilot.csv')}
panel=json.load(open(L/'../../../ideaspark_run/condition-continue-credit/behavior_testbed/r51_four_state_20261203/panel.json'))
t=[x for x in data('testbed_rows.csv') if x['state']=='M']
esc=html.escape
doc=['''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>视觉取证对照 · SFT / B51 / API</title>
<style>body{max-width:1280px;margin:0 auto;padding:16px;background:#f0f3f4;color:#162e3a;font:16px/1.55 system-ui}nav{position:sticky;top:0;background:#143649;padding:12px;border-radius:10px;z-index:1;display:flex;gap:15px;flex-wrap:wrap}nav a{color:#fff}h1{font-size:26px}h2{font-size:20px}h3{margin:4px 0}article{background:white;padding:16px;margin:16px 0;border-radius:10px}article,h2{scroll-margin-top:105px}.cols{display:grid;grid-template-columns:1fr 1fr;gap:16px}.tile{aspect-ratio:630/250;background-size:200% 400%;background-repeat:no-repeat}summary{cursor:pointer;color:#105781}details{max-width:630px}p{margin:6px 0}small{color:#375964}.draw{display:grid;grid-template-columns:repeat(8,1fr);gap:5px;text-align:center;font-size:13px}svg{display:block;width:100%;background:#f5f6f8}.hit{color:#00704e;font-weight:700}body:has(#common:checked) .other{display:none}@media(max-width:740px){.cols{grid-template-columns:1fr}.draw{grid-template-columns:repeat(4,1fr)}nav{position:static}}</style><body>
<nav><a href="#m">固定错区 · API 与本地</a><a href="#s">自然首刀 · SFT 与 B51</a><a href="#p12">童车</a><a href="#p29">水龙头</a></nav>
<h1 id="m">已经裁偏，后续四刀能否重新找到目标？</h1>
<p>同一行是 8 次独立续写，跨行列号仅供排列。每格按原图宽高分别归一到正方形。红虚框是给定的错误首窗，绿底是参考区，蓝色数字和框表示实际新增裁图顺序。下方为首次九成覆盖的新增刀序与终答。各模型自由生成计划，B51 缺席此面板。</p>''']
for f in panel:
 u=f['uid'];o,m=[r['box'] for r in f['states']['M']];w,h=o[2:]
 doc.append(f'<article><h2>{u}</h2><p>{esc(f["question"])}</p>')
 def rect(bb,style,i=0):
  x,y,r,s=[v*150/[w,h][j%2] for j,v in enumerate(bb)]
  return f'<rect x="{x}" y="{y}" width="{r-x}" height="{s-y}" {style}/>'+(f'<text x="{min(139,x)}" y="{max(12,y)}" font-size="13" fill="#143649" stroke="white" stroke-width="2" paint-order="stroke">{i}</text>' if i else '')
 for model in ['SFT','Standard','Qwen3-VL-4B-Instruct_JSON','GLM-5.4','DeepSeek-v4.1-flash']:
  g=sorted([x for x in t if x['uid']==u and x['model']==model],key=lambda x:int(x['rep']))
  assert len(g)==8
  doc.append(f'<h3>{model}　<small>命中 {sum(int(x["ever"]) for x in g)}/8　答对 {sum(int(x["y"]) for x in g)}/8</small></h3><div class="draw">')
  for x in g:
   from common import cover
   boxes=json.loads(x['boxes'])
   k=next((j for j,a in enumerate(boxes,1) if cover(a,f['focus'])>=.9),0)
   assert bool(k)==bool(int(x['ever']))
   label=f'第{k}刀' if k else '未中' if boxes else '未裁'
   y='对' if int(x['y']) else ('未交' if int(x['invalid']) else '错')
   r=rect(f['focus'],'fill="#9ce7c7" stroke="#098954"')+rect(m,'fill="none" stroke="#c34530" stroke-dasharray="4,2"')
   r+=''.join(rect(a,f'fill="none" stroke="{c}" stroke-width="1.6"',i) for i,(a,c) in enumerate(zip(boxes,['#65b4ed','#3686cc','#154f9a','#302c75']),1))
   doc.append(f'<div class="{"hit" if k else ""}"><svg viewBox="0 0 150 150">{r}</svg>{label} · {y}</div>')
  doc.append('</div>')
 doc.append('</article>')
doc.append('''<h2 id="s">48 道单目标题的首刀对照</h2><p>每组左侧黄框标位置，右侧是返回局部缩略图。指向和遵循的 Y / N / U 表示是、否、未确定。自然生成的 Caption 可以不同。</p><label><input type="checkbox" id="common"> 仅看两者均明确指向目标的 27 题</label>''')
for j,x in enumerate(cases):
 v=b[x['uid']];i=j+1
 assert int(x['id'])==int(v['id'])==i
 def tile(folder):
  f=f'{folder}/{j//8}.jpg'
  assert Image.open(L/f).size==(1260,1000)
  return f'<div class="tile" style="background-image:url({f});background-position:{j%2*100}% {j%8//2*100/3}%"></div>'
 doc.append(f'<article id="p{i}" class="{"other" if x["both"]=="False" else ""}"><h2>{i} · {x["uid"]}</h2><p>{esc(x["question"])}</p><div class="cols">')
 for name,folder,cap,target,pfr,cov,n,y,note in [('4K SFT','exec',x['sc'],x['target'],x['pfr'],x['firstcov'],x['n'],x['y'],x['why_pfr']),('B51','../exec',v['caption'],v['target'],v['pfr'],v['coverage'],v['Bn'],v['By'],v['note'])]:
  doc.append(f'<section><h3>{name}</h3>{tile(folder)}<p>{esc(cap)}</p><p>指向 {target} · 遵循 {pfr} · 覆盖 {float(cov):.1%} · {n} 裁 · 答{"对" if y=="1" else "错"}</p><small>{esc(note)}</small></section>')
 doc.append(f'</div><details><summary>查看官方参考区</summary>{tile("../ref")}</details></article>')
doc.append('</body></html>')
(L/'viewer.html').write_text('\n'.join(doc))
