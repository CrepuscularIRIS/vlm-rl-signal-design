from pathlib import Path
import json,numpy as np,pandas as pd
out=[]
def emit(f,title):
    path=Path(f+'.csv')
    d=pd.read_csv(path,keep_default_na=False,float_precision='round_trip',low_memory=False)
    if f=='kernel_auc':d=d[d['auc']!=''].copy()
    # Historical exports place some non-ranking summary rates in a column named auc.
    if f=='results':d=d[~d.panel.str.startswith('precision_')]
    if f=='selection':d=d[d.target.isin(['strict','end','later'])]
    if f=='reliability':d=d[d.panel!='reliability']
    if f=='reuse/metrics':d=d[d.AUROC!='']
    splits=['']
    if f.endswith('paired_auc'):splits=['forced','free']
    for mode in splits:
        def val(keys,default=''):
            return next((d[k] for k in keys.split() if k in d),pd.Series(default,index=d.index))
        tag=val('bench')
        q=val('score signal probe method')
        scope=''
        for k in 'tag kind panel sample goal reader y scope group arm match available method'.split():
            if k not in d or k=='method' and 'score' not in d:continue
            name=d[k].astype(str)
            if k=='y':name='Y='+name
            if k=='reader':name=name.map({'actor':'原文','sft':'中性'}).fillna(name)
            scope=scope+name+' / '
        if mode:scope=scope+mode+' / '
        if isinstance(scope,str):scope=pd.Series(scope,index=d.index)
        r=dict(panel=title,bench=tag,subset=scope.str.rstrip(' /'),target=val('label target task','Y' if f in ('g8_auc','kernel_auc') else 'gain'),score=q,
               auc=val('auc AUROC'),lo=val('lo'),hi=val('hi'),n=val('n states rows'),pos=val('pos positive'),fam=val('fam families nfam'),benches=val('benches'),pairs=val('pairs'),within=val('within_q'),paired_q=val('paired_q'),file=str(path),line=d.index+2)
        if f=='deep_auc' or f.endswith('/deep_auc') and not f.startswith('dev152'):r['target']=d['group']
        if f=='reuse/metrics':r['target']=d['task']
        if mode:
            p='f' if mode=='forced' else 'r'
            k='force' if mode=='forced' else 'free'
            r.update(auc=d[mode],lo=d[p+'lo'],hi=d[p+'hi'],n=d['n_'+k],pos=d['pos_'+k],fam=d['nfam_'+p],pairs=d['pairs_'+p])
        out.append(pd.DataFrame(r))
for name,file in [
 ('九榜 · 自主探索','nine_auc forced_valid_auc'),('九榜 · 换图续裁','fork_auc'),('九榜 · 同题首刀','g8_auc kernel_auc'),('受控题 · 命中目标','control_auc'),
 ('固定旧路径 · SFT 重答','F4_auc delay_auc results placement selection reliability stress dev152/deep_auc dev152/deep_extended caption_auc f4_pairs echo_f4 pos_f4 f4'),
 ('固定位置 · 200','auroc controls_auc guide paired_auc deep_auc comparison_auc'),
 ('重新选位 · 226','reselected/auroc reselected/controls_auc reselected/guide reselected/paired_auc reselected/deep_auc reselected/comparison_auc'),
 ('固定首刀 · SFT 提案和重答','original120 bridge_auc dev152/sft_auc dev152/sft_single dev152/sft_uncertainty'),
 ('文字和补图 · SFT','words_auc'),
 ('同轮复用 · SFT 首刀','reuse/k8_auc reuse/metrics'),('同轮复用 · SFT 几何与清晰度','reuse/S_auc reuse/S_geo reuse/clarity_auc')]:
    for x in file.split():emit(x,name)
for file,section,target,metrics in [
    ("timing_control.csv","九榜 · 首刀时序与置换","Y",["immediate","delay","perm","future","raw_now","raw_next"]),
    ("noise.csv","九榜 · 换图噪声复核",None,["U","G","dG","stop"])]:
    df=pd.read_csv(file)
    for key in metrics:
        out.append(pd.DataFrame(dict(panel=section,bench=df.get("bench","MACRO"),subset=df["scope" if target is None else "arm"],target=target or df.target,score=key,auc=df[key],lo=df[key+"_lo"],hi=df[key+"_hi"],n=df.get("q",df.get("n")),pos=df.get("pos",""),fam=df.get("fam",""),benches=df.benches,pairs=df.get("pairs",""),within="",paired_q="",file=file,line=df.index+2)))
a=pd.concat(out,ignore_index=True)
for k in 'auc lo hi within'.split():a[k]=pd.to_numeric(a[k],errors='coerce')
assert a.auc.dropna().between(-1e-9,1.000000001).all()
a.to_csv('index.csv',index=False)
print(a.groupby('panel').auc.agg(['size','count']))
html=Path('index_template.html').read_text()
for k in 'auc lo hi within'.split():a[k]=a[k].round(4)
Path('AUROC.html').write_text(html.replace('ROWS_HERE',a.to_json(orient='values',force_ascii=False).replace('</','<\\/')))
