from audit import *
import base64,hashlib,html
from PIL import Image
cases=[
('vstar:15','同一首刀，八条后缀','固定 B0 @16 的首刀历史，第二刀全为 fallback 和 original_image。先比较抽样 1 和 3，再看 0 和 4。编号从 0 起。'),
('vstar:164','黄车在首框外','首框从 x=961 开始，黄车在 x=824–856。第 3 刀已说上一刀没找到，仍回到同一个父框。比较第 3、4 刀和终答对第 3 张图的描述。'),
('treebench:332','回到原图，仍盯着另一处','三次都选了 original_image。第二刀完全落在第一刀里。第三刀略扩展，但仍未碰到标注的信号灯。'),
('vstar:142','换掉对目标位置的假设','前三刀都围绕船上乘客。第 4 刀正文转向船外，首次覆盖绿短裤的人。第 5 刀扩大视野，最后答对。'),
('vstar:3','沿用旧图也能有效放大','第一刀已覆盖围巾。第二刀以第一张图为坐标系，保留围巾并增加其呈现面积，最后答对。'),
('treebench:101','覆盖之后仍答错','第三刀几乎重取全图，几何覆盖达标。第四刀又回到上方，交卷选错。覆盖率不等于可读性。'),
('vstar:44','没有换父图也能精读','第二刀已覆盖牙刷，第三、四刀仍用原图坐标围绕牙刷放大。注意第 3 刀正文对上次观察的判断。')]
B=read(D/'sg51_mentor_20261219/raw/B51.json')
sources=read(E.parent/'premise_audit_20261219/paths.json')
a=[]
for u,title,note in cases:
    h,=B[u]['imgs']
    f=Path(sources[h]); raw=f.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==h
    W,H=refs[u]['image_size']
    assert Image.open(f).size==(W,H)
    z=dict(uid=u,title=title,note=note,q=Q[u]['question'],gt=Q[u]['answer'],refs=refs[u]['refs'],
        width=W,height=H,src='data:image/jpeg;base64,'+base64.b64encode(raw).decode(),sha=h)
    for arm in ['K','B51']:
        d=paths[u][arm]
        z[arm]=dict(**d,coverage=[round(max(best([b],z['refs']))*100,1) for b in d['b']],
                    novel=[round(novelty(b,d['b'][:i])*100,1) for i,b in enumerate(d['b'])])
    if u=='vstar:15':
        a0=D/'signed_gold_8_20261218_v1/recovery16'
        assert read(a0/'target_boxes.json')[u]==z['refs']
        for x in lines(a0/'refs/sc_ab_20261204T164351Z/eval16/results/B.jsonl'):
            if x['uid']!=u or x['arm']!='K':continue
            bs=x['boxes']
            ts=['固定首刀已经交付。请选择第二刀查看不同后缀。']+[t['text'] for t in x['turns']]
            src=['original_image']+[t['parsed']['source'] for t in x['turns'][:-1]]
            assert src[1]=='original_image' and 'fallback' in ts[1]
            sz=x['presented_images']
            assert len(sz)==len(ts)==len(bs)+1 and len(src)==len(bs)
            for b,j in zip(bs,sz[1:]):assert list(present.present_size(b[2]-b[0],b[3]-b[1]))==j
            z[str(x['rep'])]=dict(n=len(bs),b=bs,t=ts,src=src,sizes=sz,end=x['terminal'],
                y=x['Y'],a=re.search('<answer>(.*?)</answer>',ts[-1])[1],
                coverage=[round(max(best([b],z['refs']))*100,1) for b in bs],
                novel=[round(novelty(b,bs[:i])*100,1) for i,b in enumerate(bs)])
    a.append(z)
template="""<!doctype html><html lang=zh><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>找回目标 · 逐刀回看</title>
<style>
*{box-sizing:border-box}body{margin:auto;background:#f5f5f0;color:#1a3334;font:16px/1.55 system-ui;max-width:1360px;padding:2vw}h1{font-size:1.7em;margin:0}h2{font-size:1.2em}p{margin:.5em 0 1em}button,select{font:inherit;background:white;color:inherit;border:1px solid #b5c7c6;border-radius:6px;padding:6px 10px;cursor:pointer;max-width:100%}button.on{background:#085452;color:white}nav{display:flex;gap:.35em;flex-wrap:wrap;margin:.7em 0}article{background:white;border:1px solid #d9e1df;border-radius:10px;padding:14px;min-width:0}main{display:grid;grid-template-columns:1.3fr 1fr;gap:1em}pre{font:15px/1.5 system-ui;white-space:pre-wrap;overflow-wrap:anywhere}small{color:#4d6866}svg{display:block;width:100%;max-height:52vh;background:#192627;margin:.5em 0}.info{background:#e4efea;padding:.7em;border-radius:6px}b{font-weight:650}#note{color:#065d55}#keys{margin-top:10px}#step{font-variant-numeric:tabular-nums}#q{margin:.55em 0}details{margin-top:.6em}
@media(max-width:760px){main{display:block}article{margin-top:8px}body{padding:12px}h1{font-size:1.4em}button,select{font-size:14px}svg{max-height:36vh}}
</style>
<h1>找回目标 · 逐刀回看</h1>
<small>固定首刀 K8 与自然 B11　/　7 个指定案例　/　原图与题号已核对 SHA-256</small>
<nav><select id="pick" aria-label="题目"></select><select id="arm" aria-label="模型"><option value="K">旧 K0 @51</option><option value="B51">B0 @51</option></select></nav>
<div id="note"></div><pre id="q"></pre><nav id="steps"></nav>
<main><article><b>原图上的实际位置</b><div id="keys"><span style="color:#007458">■ 标注目标</span>　<span style="color:#b64700">■ 本刀</span>　蓝色虚线为所选父框，白色为其他旧框</div>
<svg id="map" xmlns="http://www.w3.org/2000/svg"></svg>
<small>右侧或下方用原图像素按执行框展示范围。浏览器缩放与模型预处理可能有差异。标注只供复盘，模型看不到。</small>
<details><summary>题目记录与原图校验</summary><pre id="meta"></pre></details></article>
<article><b id="step"></b><pre id="caption"></pre><div class="info" id="stat"></div>
<svg id="zoom" xmlns="http://www.w3.org/2000/svg"></svg><small id="answer"></small></article></main>
<p><small>按钮对应助手发起请求的轮次。正文在本刀回图前生成。新增范围按本刀面积中位于过去裁图并集之外的比例计算。初始原图不计入。可用左右方向键切换。</small></p>
<script>
const data=DATASET, el=x=>document.getElementById(x), pick=el('pick'), arm=el('arm')
data.forEach((v,i)=>pick.add(new Option((i+1)+'　'+v.uid+'　'+v.title,i)))
let step=0
function make(name,attrs,root){const n=document.createElementNS('http://www.w3.org/2000/svg',name);for(const [k,v] of Object.entries(attrs))n.setAttribute(k,v);root.appendChild(n);return n}
function render(i){
 const a=data[pick.selectedIndex],d=a[arm.value],w=a.width,h=a.height
 step=i=Math.max(0,Math.min(i,d.n))
 el('q').textContent=a.q
 el('note').textContent=(arm.value=='K'||pick.selectedIndex==0)?a.note:'同题 B0 的自然轨迹。两边第一刀的历史可能不同。'
 el('meta').textContent=[a.uid,w+' × '+h,JSON.stringify(a.refs),a.sha].join('\\n')
 el('steps').replaceChildren()
 for(let t=0;t<=d.n;t++){let b=document.createElement('button');b.textContent=t==d.n?'交卷':t+1;b.className=t==i?'on':'';b.onclick=()=>render(t);el('steps').appendChild(b)}
 const m=el('map'),z=el('zoom')
 function draw(root,box){root.replaceChildren();root.setAttribute('viewBox',[box[0],box[1],box[2]-box[0],box[3]-box[1]].join(' '));root.style.aspectRatio=(box[2]-box[0])+'/'+(box[3]-box[1]);make('image',{x:0,y:0,width:w,height:h,href:a.src},root)}
 draw(m,[0,0,w,h])
 function rect(b,c,t,dash=''){make('rect',{x:b[0],y:b[1],width:b[2]-b[0],height:b[3]-b[1],fill:'none',stroke:c,'stroke-width':t,'stroke-dasharray':dash,'vector-effect':'non-scaling-stroke'},m)}
 d.b.slice(0,i).forEach(b=>rect(b,'#ffffffac',1.2))
 el('caption').textContent=d.t[i]
 el('answer').textContent='参考答案 '+a.gt+'　·　模型 '+(d.a??'无')+'　·　'+(d.y?'正确':'未答对')
 if(i<d.n){
  const b=d.b[i],k=Number(d.src[i].split('_')[1])
  if(k)rect(d.b[k-1],'#599cff',3,'7 4')
  rect(b,'#ff7814',3)
  el('step').textContent='第 '+(i+1)+' 刀　·　'+d.src[i]
  el('stat').textContent='绝对框 ['+b.join(', ')+']　·　呈现 '+d.sizes[i+1].join('×')+'　·　目标覆盖 '+d.coverage[i]+'%　·　新增范围 '+d.novel[i]+'%'
  z.style.display='block';draw(z,b)
 }else{el('step').textContent='末轮';el('stat').textContent='共 '+d.n+' 刀　·　'+d.end;z.style.display='none'}
 for(const r of a.refs){rect(r,'#102929',5);rect(r,'#30ffae',3)}
}
function reset(){
 arm.replaceChildren()
 if(!pick.selectedIndex)for(let i of [1,3,0,4,2,5,6,7])arm.add(new Option('B0 @16　抽样 '+i,i))
 else{arm.add(new Option('旧 K0 @51','K'));arm.add(new Option('B0 @51','B51'))}
 render(pick.selectedIndex?0:1)
}
pick.onchange=reset
arm.onchange=()=>render(pick.selectedIndex?0:1)
document.addEventListener('keydown',e=>{if(e.target.tagName!='SELECT'&&['ArrowRight','ArrowLeft'].includes(e.key))render(step+(e.key=='ArrowRight'?1:-1))})
reset()
</script></html>"""
(out/'cases.html').write_text(template.replace('DATASET',json.dumps(a,ensure_ascii=False).replace('</','<\\/')))

