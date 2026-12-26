from stats import *
from collections import Counter
def load(tag,partial=False):
    proposal=tag[-3:]
    r=json.loads((E/'actions.json').read_text())[proposal]
    panel=list(map(json.loads,(E/'panel.jsonl').open()))
    g={k:np.mean([v['y'] for v in vs]) for k,vs in json.loads((E/'grades.json').read_text()).items()}
    ref=pd.read_csv(E/'families.csv').query('tag==@proposal').set_index('uid')
    vals=list(map(json.loads,(O/(tag+'.jsonl')).open()))
    assert len(set(z['i'] for z in vals))==len(vals)
    if not partial:assert len(vals)==152 and (O/(tag+'.exit')).read_text().strip()=='0'
    rows=[];checks=[]
    for z in vals:
        i=z['i'];a=panel[i];row=r[i];u=a['uid']
        assert u==z['uid']==row['uid'];base=g[row['ids']['STOP']]
        by={t['j']:t for t in z['arr']}
        ys=lambda kind:[g[v['key'][5:]] if v['key'].startswith('crop:') else base for v in row[kind]]
        yr,yc=ys('real'),ys('control')
        assert np.allclose([base,np.mean(yr),np.mean(yc)],ref.loc[u,['immediate','real','control']].values.astype(float))
        for k in range(8):
            t=by.get(k);ac=row['real'][k];co=row['control'][k]
            assert bool(t)==ac['key'].startswith('crop:')
            mc=z['g1']['p'] is not None
            d=dict(tag=tag,fam=a['sha'],uid=u,source=a['source'],j=k,crop=int(bool(t)),real_key=ac['key'],control_key=co['key'],mc=mc,U=base,R=yr[k],C=yc[k],Cbar=np.mean(yc),P0=z['g0']['g'],P1=z['g1']['g'])
            if t:
                assert t['key']==ac['key'][5:]
                d.update(ll=t['ll'][0],depend=t['ll'][0]-t['low'][0],boxdepend=t['ll'][1]-t['low'][1])
                for ty in ['raw','clean']:
                    p=t[ty];g1=z['g1'];v=score(d['P0'],d['P1'],p['g'],mc)
                    v.update(commit=p['commit']-g1['commit'],weighted=v['positive']*max(0,d['depend']),oddspos=max(0,v['odds']))
                    if mc:
                        a0=np.array(g1['p']);a1=np.array(p['p']);m=(a0+a1)/2
                        v.update(entropy=a1@np.log(a1)-a0@np.log(a0),js=(a1@np.log(a1/m)+a0@np.log(a0/m))/2)
                    d.update({ty+'_'+name:v1 for name,v1 in v.items()})
            rows.append(d)
    return pd.DataFrame(rows)
def half(x,meas):
    out=[]
    for fam,g in x.groupby('fam'):
        for j in [0,1]:
            a=g[g.j//4==j];b=g[g.j//4!=j]
            assert len(a)==len(b)==4
            shared=set(a[a.crop==1].real_key)&(set(b.real_key)|set(b.control_key))
            v=a[meas].mean().to_dict()
            out.append(dict(**v,fam=fam,uid=g.uid.iloc[0],source=g.source.iloc[0],which=j,U=g.U.mean(),L=(b.R-b.C).mean(),J=(b.R-b.U).mean(),Lc=(a.R-a.C).mean(),strict=not shared,allcrop=(g.crop==1).all() and g.control_key.str.startswith('crop:').all(),mc=g.mc.iloc[0]))
    u=pd.DataFrame(out);u['guide']=u.L>0;u['both']=(u.L>0)&(u.J>0);u['own']=u.Lc>0;u['change']=u.L!=0;u['absL']=u.Lc.abs()
    return u
def run(tag,partial=False):
    x=load(tag,partial)
    if partial:return x
    x.to_csv(O/(tag+'_slots.csv'),index=False)
    x=x.fillna(0)
    sm=names+['commit','weighted']
    main=[t+'_'+s for t in ['raw','clean'] for s in sm]+['depend','ll','boxdepend','crop']
    extra=[t+'_'+s for t in ['raw','clean'] for s in ['entropy','js']]
    h=half(x,main+extra)
    h.to_csv(O/(tag+'_half.csv'),index=False)
    z=x[x.crop==1].copy();z['rise']=z.R>z.U;z['beats']=z.R>z.Cbar;z['both']=z.rise&z.beats
    z['paired']=z.R>z.C
    a=[];b=[]
    def add(d,scope,label,ms=main,mode='all',ref='raw_gate'):
        a.extend(stats(d,scope,label,ms,ref,mode))
    for lab in ['guide','both','own','change']:
        add(h,'half',lab,main+['Lc','absL'])
    for label,y in [('strict',h[h.strict]),('allcrop',h[h.allcrop]),('changed',h[h.change]),('mc',h[h.mc])]:
        if y is not None:add(y,label,'guide',main+extra if label=='mc' else main)
    add(h,'half','guide',mode='source')
    for which in [0,1]:
        add(h[h.which==which],'fold'+str(which),'guide')
    add(h[h.change],'changed','guide',mode='source')
    for lab in ['rise','beats','both','paired']:
        add(z,'action',lab)
        add(z[z.mc],'action_mc',lab,main+extra)
        add(z,'action',lab,mode='fam')
        b+=supply(z,'action',lab,main,'raw_gate')
    for m in ['raw_surplus','raw_odds','raw_weighted']:
        for key,y,label in [('half_vs_positive',h,'guide'),('action_vs_positive',z,'both')]:
            add(y,key,label,['raw_positive',m],ref='raw_positive')
    pd.DataFrame(a).to_csv(O/(tag+'_auc.csv'),index=False)
    pd.DataFrame(b).to_csv(O/(tag+'_supply.csv'),index=False)
    print(tag,len(z),z.rise.sum(),z.both.sum(),len(h),h.guide.sum(),h.both.sum(),h.change.sum(),h.strict.sum())
if __name__=='__main__':
    for tag in ['b51','a51']:run(tag)
