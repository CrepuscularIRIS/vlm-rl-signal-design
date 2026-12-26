"""Single local file with filters. No external scripts or telemetry."""
import pandas as pd,json
from pathlib import Path
z=pd.read_csv('coverage.csv',float_precision='round_trip')
names=['block','setting','target','comparison','score','status','n','latest_n','auc','latest_auc','difference','latest_lo','latest_hi','reselected_auc','source','line','latest_file','latest_line2','reselected_file','reselected_line2','archive_file']
v=z.reindex(columns=names)
data=v.to_json(orient='values',force_ascii=False,double_precision=8).replace('</','<\\/')
page=r"""<!doctype html><html lang=zh-CN><meta charset=utf-8><title>Latest · AUROC 复核</title>
<style>
body{font:15px system-ui;color:#132d3b;margin:2.5vw;background:#f5f7f9} h1{margin:8px 0;font-size:28px}
.box{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin:1.2em 0}
button,select,input{font:inherit;background:white;border-radius:6px;border:1px solid #c2d0da;padding:7px 12px;color:#133043}
button{cursor:pointer}button:disabled{opacity:.4}
.hold{max-height:65vh;overflow:auto;background:white;border-radius:10px}
table{width:100%;border-collapse:collapse;white-space:nowrap;font:13px ui-monospace,monospace;font-variant-numeric:tabular-nums}
th,td{padding:8px;text-align:right;border-bottom:1px solid #e1e9eb}th{position:sticky;top:0;background:#123848;color:#fff}
td:nth-child(-n+6){text-align:left} tr:hover{background:#e4f3ff}a{color:#00675e}p{max-width:1000px;line-height:1.65} small{color:#496674}
</style>
<small>视觉探索研究　/　2026-12-25　/　离线复核</small>
<h1>移除历史回图后，读数发生了什么变化？</h1>
<p>每行对应旧索引的一条统计记录。保留原图、最后一次回图和全部文字。差值为 latest 减原值。重选列另用 latest 分数选取窗口，样本不同。点击行末文件查看上下文。空格表示该口径没有可报告值。</p>
<div class=box>
<select id=b aria-label=面板><option value="">全部面板</option></select>
<select id=s aria-label=口径><option value="">全部口径</option></select>
<input id=q type=search size=31 placeholder="搜索，如 success late_only pos" aria-label=关键词>
<button id=reset>清空筛选</button>
<a href=coverage.csv>完整 CSV</a><a href=REPORT.zh.md>阅读报告</a><a href=supplement.html>查看补充面板</a></div>
<div class=box><button id=prev>上一页</button><b id=count></b><button id=next>下一页</button></div>
<div class=hold id=sc><table><thead><tr id=toprow></tr></thead><tbody id=tb></tbody></table></div>
<p>同一图族可能贡献多行，不能把记录条数视作独立试验。区间为 latest 单项的图族重抽区间。固定旧终局时，仅重新读取分数，结局仍来自旧路径。档案复核只核对原结果，不填写 latest。</p>
<script>
const rows=DATA, $=x=>document.getElementById(x), names={archive:'档案复核',latest:'Latest 复测',fixed_terminal:'固定旧终局',same_input:'输入不变',unavailable:'缺测'}
const label=['面板','分组','标签','比较','分数','口径','旧 n','新 n','Full','Latest','差值','下界','上界','重选','旧文件','新文件','重选文件']
let i=0,a=[],size=100
for(let [key,j] of [['b',0],['s',5]]){for(let val of new Set(rows.map(r=>r[j])))$(key).add(new Option((names[val]||val)+' ('+rows.filter(x=>x[j]===val).length+')',val))}
for(let txt of label){const z=document.createElement('th');z.textContent=txt;$('toprow').appendChild(z)}
function render(){
 $('prev').disabled=i===0;$('next').disabled=i+size>=a.length
 $('count').textContent=a.length? (i+1)+'–'+Math.min(i+size,a.length)+' / '+a.length+' 条':'未找到记录'
 $('tb').replaceChildren();$('sc').scrollTop=0
 for(let r of a.slice(i,i+size)){
 const tr=$('tb').insertRow()
 for(let j=0;j<14;j++){
 let c=tr.insertCell(),v=r[j];c.textContent=v==null?'·':j===5?names[v]:j<8?v:v.toFixed(3)
 if(j>=8&&v!=null)c.title=v.toString()
 }
 for(let j of [14,16,18]){
 let c=tr.insertCell(),path=r[j]||(j===16?r[20]:'')
 if(!path)continue
 let link=document.createElement('a');link.href=path;link.title=path;link.textContent=path.split('/').pop()+(r[j+1]?' #'+r[j+1]:'');c.appendChild(link)
 }
 }
}
function filter(){i=0;let terms=$('q').value.toLowerCase().trim().split(/\s+/);a=rows.filter(r=>(!$('b').value||$('b').value===r[0])&&(!$('s').value||$('s').value===r[5])&&terms.every(x=>r.slice(0,6).join(' ').toLowerCase().includes(x)));render()}
for(let key of ['b','s','q'])$(key).oninput=filter
$('reset').onclick=()=>{$('b').value=$('s').value=$('q').value='';filter()}
$('prev').onclick=()=>{i-=size;render()};$('next').onclick=()=>{i+=size;render()};filter()
</script></html>"""
Path('AUROC.html').write_text(page.replace('rows=DATA','rows='+data))
s=pd.read_csv('supplement.csv',float_precision='round_trip',low_memory=False)
def join(cols):
 return s[cols.split()].fillna('').astype(str).apply(lambda x:'/'.join(f for f in x if f!=''),axis=1)
z=s.rename(columns={'source':'block','old_file':'source','old_line':'line','old_auc':'auc','old_n':'n','latest_line':'latest_line2','reselected_line':'reselected_line2','diff':'difference'})
z['setting']=join('reader y scope group available tag kind threshold split')
z['comparison']=join('match arm')
z['target']=join('target goal')
z['score']=join('score method')
z['status']=s['where'].map({'both':'latest','left_only':'unavailable','right_only':'new'})
ds=z.reindex(columns=names).to_json(orient='values',force_ascii=False,double_precision=8).replace('</','<\\/')
h=page.replace('rows=DATA','rows='+ds).replace("names={archive", "names={new:'新出现',archive").replace('href=coverage.csv','href=supplement.csv').replace('href=supplement.html>查看补充面板','href=AUROC.html>返回主索引').replace('每行对应旧索引的一条统计记录。','收录 Gold Echo 与 Positive Evidence 的补充检验。强答与续裁分行显示。').replace('移除历史回图后，读数发生了什么变化？','补充面板 · 换图、续裁与正增益')
Path('supplement.html').write_text(h)
