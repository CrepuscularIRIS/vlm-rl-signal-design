from analysis import *
ds=load()
assert len(ds)==1668
rows=list(csv.DictReader(open('pairs.csv')))
def data(r):
    i=int(r['idx']);j,a,b=pairs[i]
    q=qs[j];g=gold[q['uid']]
    x={k:float(r[k]) for k in ['L','L_orig','pR','pC','QA','QB','VR','VC','greedy_L']}
    x.update(i=i,uid=q['uid'],q=q['q'],gt=g['answer'],cap=q['cap'],views=[q['real'],q['blur'],acts[a]['marked'],acts[b]['marked'],acts[a]['tile'],acts[b]['tile']],answers=[ds['read',j,c,n,m]['draws'] for c,n,m in [('real','none','now'),('blur','none','now'),('real',a,'uniform'),('real',b,'uniform')]],pick=[ds['pick',i,k,c]['draws'] for c in ['real','blur'] for k in [0,1]])
    return x
page="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Locate | Qwen3-VL-4B</title>
<style>body{max-width:1080px;margin:2em auto;padding:0 16px;font:16px/1.55 system-ui;color:#172b42;background:#f3f6f9}small{color:#4a6379}h1{margin:.25em 0;font-size:25px}nav{display:flex;gap:6px;flex-wrap:wrap;margin:15px 0}select,button{border:1px solid #c6d4de;background:white;padding:9px 12px;border-radius:6px;font:inherit}button{cursor:pointer}button:hover{background:#e2eff5}#panels{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}figure,article{margin:0;padding:15px;background:white;border-radius:10px}img{width:100%;height:250px;object-fit:contain;display:block;background:#f7f7f7}figcaption{padding:8px 0;font-weight:600}#q{white-space:pre-line}#stats{font-size:18px;color:#115e58;display:flex;flex-wrap:wrap;gap:20px;padding:15px 0}#note{font-size:14px;color:#486279}#raw{white-space:pre-wrap;font-size:14px}@media(max-width:630px){img{height:170px}figure{padding:7px}body{font-size:14px}}</style>
<small>QWEN3-VL-4B-INSTRUCT · 本地开发面板 · 37 个图族</small><h1>首裁细节能否帮助选好下一刀？</h1>
<nav><select id="group"><option value="all">全部候选</option><option value="plus">正收益</option><option value="minus">负收益</option><option value="same">收益为零</option></select><select id="which"></select><button id="prev">上一对</button><button id="next">下一对</button></nav>
<article><strong id="q"></strong><p id="note"></p><div id="gt"></div></article><div id="stats"></div><section id="panels"></section>
<article style="margin-top:14px"><b>原始选框输出</b><p id="raw"></p><small>候选 1、2 为固定物理区域。两次呈现分别按 1、2 和 2、1 排列。首裁每种条件 8 抽。下方实际回图只给独立读者，选框时不可见。读者每条件 4 抽。单对变化可能来自采样，整体结果按图族等权。</small></article>
<script>const rows=__DATA__; const el=id=>document.getElementById(id);let w=el('which');const pct=x=>(100*x).toFixed(1)+'%';const pp=x=>(100*x).toFixed(2)+' pp';
function show(){let r=rows[+w.value];if(!r)return;el('q').textContent=r.q;el('note').textContent='首刀原文  '+r.cap;el('gt').textContent='参考答案  '+r.gt;el('stats').textContent='真实侧 '+pct(r.VR)+'　低清侧 '+pct(r.VC)+'　统一文字收益 '+pp(r.L)+'　原文收益 '+pp(r.L_orig);
const titles=['真实首裁 · 选 1 '+pct(r.pR),'低清首裁 · 选 1 '+pct(r.pC),'候选 1','候选 2','回图 1 · 读者答对 '+pct(r.QA),'回图 2 · 读者答对 '+pct(r.QB)];
let box=el('panels');box.replaceChildren();r.views.forEach((url,k)=>{let f=document.createElement('figure'),a=document.createElement('a'),im=new Image(),cap=document.createElement('figcaption');cap.textContent=titles[k];im.src=url;im.alt=titles[k];a.href=url;a.target='_blank';a.append(im);f.append(cap,a);if(k<2||k>=4){let t=document.createElement('small');t.textContent='读者输出  '+r.answers[k<2?k:k-2].map(t=>t.trim()||'∅').join(' / ');f.append(t)}box.append(f)});el('raw').textContent=r.pick.map((v,i)=>['真实 AB','真实 BA','低清 AB','低清 BA'][i]+'   '+v.map(t=>t.trim()||'∅').join('  ')).join('\\n');location.hash=r.i}
function set(){let f=el('group').value;w.replaceChildren();for(let r of rows){if(f==='all'||f==='plus'&&r.L>0||f==='minus'&&r.L<0||f==='same'&&r.L===0)w.add(new Option('#'+r.i+'  '+r.uid+'  '+pp(r.L),r.i))}if(f==='all'&&location.hash)w.value=location.hash.slice(1);if(w.selectedIndex<0)w.selectedIndex=0;show()}
el('group').onchange=set;w.onchange=show;for(let [k,v] of [['prev',-1],['next',1]])el(k).onclick=()=>{w.selectedIndex=(w.selectedIndex+v+w.length)%w.length;show()};set()</script></html>"""
Path('viewer.html').write_text(page.replace('__DATA__',json.dumps([data(r) for r in rows],ensure_ascii=False).replace('<','\\u003c')))
