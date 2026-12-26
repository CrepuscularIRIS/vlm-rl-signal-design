"""Post-hoc paired comparisons of changes, incl. exclusion of donor rows."""
from analysis_ab import *
def compute(sub):
    out=[]; fam=[]; subfam=[]; ds=[];weights=[]
    for r,g,old in sub:
        y,ks=raw(g,r)
        def contrasts(y,ks):
            d,i,j=margins(y,ks)
            q={k:win(v).mean() for k,v in d.items()}
            a=q['T']-q['G'];b=q['sharedT']-q['sharedG'];c=q['fixedT']-q['fixedG']
            return dict(gap=a,shared_gap=b,fixed_gap=c,shrink=a-b,shrink_fixed=a-c,
              T_drop=q['T']-q['sharedT'],G_gain=q['sharedG']-q['G'],pre_cap=q['pre']-q['cap'],
              pre_post=q['pre']-q['post'],pre_shared=q['pre']-q['sharedT'],
              T0_T1=q['host0']-q['host1'],pre_length=q['pre']-q['length'])
        v=contrasts(y,ks)
        lp0=np.array(r['lp']['0']);lp1=np.array(r['lp']['1']);lp2=np.array(r['lp']['2'])
        v['host_shift_lp']=((lp1[2:]+lp2[2:])/2-lp0[2:]).mean()
        out.append(list(v.values()));fam.append(g['fam'])
        if min(sum(y[2:]),6-sum(y[2:]))>=2:
            z=contrasts(y[2:],{k:u[2:,2:] for k,u in ks.items()})
            subfam.append(g['fam']);ds.append(list(z.values()))
    def table(a,fs,keys):
        _,inv,c=np.unique(fs,return_inverse=True,return_counts=True)
        return dict(zip(keys,boot(family_mean(np.array(a),inv,c))))
    return {'all':table(out,fam,v),'no_donor':table(ds,subfam,z)}
if __name__=='__main__':
    data0=list(data_rows())
    out={}
    for tag,f in [('sg9',lambda v:v==9),('sg10_16',lambda v:v>9)]:
        sub=[r for r in data0 if f(r[0]['step'])]
        out[tag]=compute(sub)
        print(tag,out[tag]['all'],out[tag]['no_donor']['shrink'])
    (base/'contrasts.json').write_text(json.dumps(out,indent=2))
