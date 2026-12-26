from pathlib import Path
import csv,html
O=Path(__file__).resolve().parent
rows=list(csv.DictReader(open(O/'pilot.csv')))
esc=html.escape
doc=['''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>首刀执行核查 · B51</title>
<style>body{margin:auto;max-width:1110px;background:#f3f4ef;color:#173033;font:16px/1.55 system-ui;padding:18px}h1{font-size:28px;margin-bottom:0}nav{position:sticky;top:0;z-index:3;padding:10px;background:#123b3d;color:white;border-radius:10px;display:flex;gap:10px;flex-wrap:wrap;align-items:center}select,button{font:inherit;padding:4px 9px;border:0;border-radius:5px;background:white;color:#123b3d}article{background:white;padding:18px;margin:16px 0;border-radius:10px;scroll-margin-top:95px}h2{font-size:18px;color:#125651}p{margin:6px 0}.box{aspect-ratio:630/250;background-size:200% 400%;background-repeat:no-repeat;border-radius:6px}.side{display:grid;grid-template-columns:1fr 1fr;gap:10px}small{color:#426563}.read{padding:10px;background:#e0f3ea}body[data-s="plan"] .more,body[data-s="exec"] .reveal{display:none}body[data-s="exec"] .side{grid-template-columns:1fr;max-width:750px}a{color:#11676e}nav a{color:white} @media(max-width:720px){.side{grid-template-columns:1fr}nav{position:relative}}</style>
<body data-s="both"><h1>说要查哪里，实际裁到哪里？</h1>
<p>48 个 B51 首刀 · 原图按评测协议复原。每组左图黄线标记区域，右图为局部缩略图。参考框局部仅用于核对对象，统一文字重答用的是外扩参考区。</p>
<nav><select id="stage"><option value="both">全部对照</option><option value="plan">仅问题和计划</option><option value="exec">隐藏参考框和答案</option></select><select id="selection"><option value="all">全部 48 题</option><option value="strict">计划确认指向目标</option><option value="miss">首刀未达九成</option><option value="wrong">自然答错</option><option value="flip">统一文字换框后正误改变</option></select><span id="count"></span><a href="#p19">牙刷</a><a href="#p25">横幅</a><a href="#p35">杆顶</a></nav>''']
for j,r in enumerate(rows):
 i=j+1
 assert int(r['id'])==i
 def side(folder,name):
  f=f'{folder}/{j//8}.jpg';assert (O/f).exists()
  return f'<div class="{"reveal" if folder=="ref" else ""}"><b>{name}</b><div class="box" style="background-image:url({f});background-position:{j%2*100}% {j%8//2*100/3}%"></div></div>'
 def good(k):return '对' if float(r[k]) else '错'
 tags=' '.join(k for k,cond in [('all',True),('miss',r['Bfirst']=='0'),('strict',r['target']=='Y'),('wrong',r['By']=='0'),('flip',good('nat')!=good('ref'))] if cond)
 doc.append(f"""<article id="p{i}" data-tags="{tags}"><h2>{i:02d} · {r['uid']}</h2>
 <p>{esc(r['question'])}</p><p><strong>Caption</strong>　{esc(r['caption'])}</p>
 <div class="more"><div class="side">{side('exec','执行框与真实取景')}{side('ref','官方目标及局部')}</div>
 <div class="reveal"><p>指向目标 <b>{r['target']}</b> · {r['why']}　遵循计划 <b>{r['pfr']}</b> · {r['note']}</p>
 <p>覆盖 {float(r['coverage']):.1%}　占比 {float(r['occupancy']):.2%}　回图内可见目标 {float(r['shown_w']):.1f} × {float(r['shown_h']):.1f} px</p>
 <p class="read">统一文字直接答　执行框 {good('nat')} → 外扩参考框 {good('ref')}　｜　自然全程 {r['Bn']} 裁，{good('By')}</p></div></div></article>""")
doc.append('''<script>const stage=document.querySelector('#stage'),sel=document.querySelector('#selection');const update=()=>{document.body.dataset.s=stage.value;sel.disabled=stage.value!=='both';let n=0;for(const a of document.querySelectorAll('article')){a.hidden=!sel.disabled&&!a.dataset.tags.split(' ').includes(sel.value);if(!a.hidden)n++}document.querySelector('#count').textContent=n+' 题'};stage.onchange=sel.onchange=update;for(const a of document.querySelectorAll('nav a'))a.onclick=()=>{sel.value='all';update()};update()</script></body></html>''')
(O/'viewer.html').write_text('\n'.join(doc))
