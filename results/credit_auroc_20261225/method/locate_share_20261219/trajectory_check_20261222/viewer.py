import json,csv,html
from collections import defaultdict
from pathlib import Path
esc=lambda s:html.escape(str(s))
fmt=lambda v: f'{float(v):.3f}' if v is not None else '—'
data=defaultdict(list)
key=lambda r:(r['uid'],int(r['rep']),int(r['k']))
effects={key(r):r for r in csv.DictReader(open('all_turns.csv'))}
pairs={key(r):r for r in map(json.loads,open('pairs.jsonl'))}
for r in map(json.loads,open('requests.jsonl')):
 data[r['uid'].split('_')[-1]+'-'+str(r['rep'])].append(r)
assert len(data)==432
def pic(f):
 if not Path(f).exists():return '<small>清单未匹配原图</small>'
 return f'<a href="{f}" target="_blank"><img loading="lazy" src="{f}"></a>'
def view(r,k):return pic('views/'+r[k][1]+'.jpg')
out=['''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>B16 · 相邻两刀复核</title>
<style>
body{margin:0 auto;padding:20px;max-width:1120px;font:16px/1.55 system-ui;background:#f4f6f8;color:#152c42}
a{color:#096765;text-decoration:none} small{color:#546575}header,article{background:white;border-radius:12px;padding:18px;margin-bottom:12px}
h1,h2,h3{margin:6px 0} h1{font-size:25px} h2{font-size:20px} h3{font-size:17px}
nav{position:sticky;top:0;padding:12px;background:#14354b;border-radius:9px;margin:12px 0} select,input{max-width:100%;padding:7px;margin:3px;border-radius:5px;border:none}
.row{display:grid;grid-template-columns:30% 1fr;gap:18px;border-top:1px solid #d2dfe5;padding:16px 0}
img{width:100%;max-height:270px;object-fit:contain;background:#f4f6f8}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font:14px/1.5 monospace}p{margin:6px 0}details summary{cursor:pointer;color:#126164}
b{color:#08625b}em{color:#a93526;font-style:normal;font-weight:650}.tag{background:#e3f4ed;padding:3px 7px;border-radius:5px;font-size:14px;display:inline-block}
@media(max-width:650px){.row{display:block}body{padding:7px}nav{position:static}}
</style>
<header><h1>B16　从计划到回图</h1>
<p>432 条选择题轨迹与一组固定首裁对照。点击图像查看缩略图原尺寸。过程项及总优势是静态重算，回拨比例 0.25。插文分来自强答模板，无法视作自然生成中间值。</p>
<a href="#vstar">同框异文</a>　<a href="#12700-0">船与石墙</a>　<a href="#11936-1">玻璃窗</a>　<a href="#9039-7">骑手</a>　<a href="#4245-4">转弯</a>　<a href="#22430-5">湖面</a>　<a href="#1376-5">卡车</a></header>
<nav><select id="filter"><option value="">所有轨迹</option><option value="trigger">含 71 个窗口之一</option><option value="cross">先降后超过裁前</option><option value="up">含总优势负转正</option><option value="down">含总优势正转负</option><option value="wrong">未答对</option></select><input placeholder="题号或关键词" id="q"><select id="list"></select></nav>
<article id="vstar"><h2>VStar 86　固定首裁与第二刀动作</h2><p>垃圾桶是什么颜色？A 黑色　B 银色　C 黄色　D 绿色。参考 A。B16 后缀，冻结 SFT 读分。仅此例展示原图及原图裁区预览。</p>''']
out+=['<div style="display:flex;gap:1%;align-items:center">'+''.join(pic('vstar'+str(i)+'.jpg') for i in range(3))+'</div>']
for r in csv.DictReader(open('siblings.csv')):
 if r['uid']=='vstar:86' and r['rep'] in ['0','7']:
  out.append(f"""<h3>rep {r['rep']}　原文 {fmt(r['first'])} → {fmt(r['G'])}　中性 {fmt(r['M'])}　提交 {r['sent']}</h3><pre>{esc(r['action'])}</pre>""")
out.append('<small>两条路径都直接交卷。中性条件统一历史正文与行为头，不能由这一对推断文字造成最终对错。</small></article>')
for name,rs in sorted(data.items()):
 a=rs[0];tags=set();short=a['uid'].split(':')[-1]+' / '+str(a['rep'])
 if not a['Y']:tags.add('wrong')
 t=[f"""<h2>{short}　参考 {esc(a['gold'])}　{'正确' if a['Y'] else '未答对'} · {a['end']}</h2><div class="row">{view(a,'rootview')}<pre>{esc(a['question'])}</pre></div>"""]
 for r in rs:
  p=pairs.get(key(r));e=effects.get(key(r))
  t.append(f"""<div class="row"><div>{view(r,'view')}<br><small>回图 {r['k']} · {esc(r['view'][0])}<br>{esc(r['source'])} · 原图像素框 {esc(r['box'])}</small></div><div><h3>第 {r['k']} 刀　{esc(r['behavior'])}　Gold {fmt(r['pre'])} → {fmt(r['post'])}　插文 {fmt(r['mid'])}</h3><p>{esc(r['caption'])}</p>""")
  if e:
   tags.add(e['direction'])
   t.append(f"""<p>过程 {fmt(e['base'])} → {fmt(e['back'])}　终局 {fmt(e['outcome'])}　<b>总优势 {fmt(e['total'])} → {fmt(e['after'])}</b> {'<em>翻号</em>' if e['direction']!='keep' else ''}</p>""")
  if p:
   if p['cross']:tags.add('cross')
   if p['trigger']:tags.add('trigger')
   text='下一刀 · '+{'disjoint':'不相交','zoom':'框内缩小','widen':'向外扩大','overlap':'部分相交','repeat':'相同'}[p['geo']]
   if p['trigger']:text+='　入选 71'
   if p['next_before'] is not None:text+=f"　下一刀前后独立重答 {int(p['next_before'])}/4 → {int(p['next_after'])}/4"
   t.append(f'<p class="tag">{esc(text)}</p>')
  t.append('<details><summary>原始请求</summary><pre>'+esc(r['req'])+'</pre></details></div></div>')
 t.append('<h3>最后输出</h3><pre>'+esc(a['submit'])+'</pre>')
 out.append(f"""<article hidden id="{name}" data-tags="{' '.join(sorted(tags))}">{''.join(t)}</article>""")
out.append('''<script>
const els=[...document.querySelectorAll("article")], q=document.querySelector("#q"), f=document.querySelector("#filter"), list=document.querySelector("#list")
function show(id){for(const a of els)a.hidden=a.id!==id;list.value=id}
function draw(){const found=els.filter(a=>(!f.value||(a.dataset.tags||"").split(" ").includes(f.value))&&a.textContent.toLowerCase().includes(q.value.trim().toLowerCase()))
list.replaceChildren(...found.map(a=>new Option(a.querySelector("h2").textContent,a.id)))
if(!found.length)list.add(new Option("未匹配",""))
const id=location.hash.slice(1);show(found.some(a=>a.id===id)?id:list.value)}
q.oninput=f.onchange=draw
list.onchange=()=>{history.replaceState(null,"","#"+list.value);show(list.value);scrollTo(0,0)}
onhashchange=()=>{q.value=f.value="";draw();scrollTo(0,0)}
draw()
</script></html>''')
Path('viewer.html').write_text('\n'.join(out))
