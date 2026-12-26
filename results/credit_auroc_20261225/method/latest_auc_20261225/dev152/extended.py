from analyze import half
from stats import *
import itertools,sys
from scipy.stats import rankdata
def run(tag):
 x=pd.read_csv(tag+'_slots.csv',float_precision='round_trip').fillna(0)
 x['abs']=x.raw_signed.abs()
 x['posjs']=x.raw_js*(x.raw_signed>0)
 x['posent']=x.raw_entropy.clip(lower=0)
 x['fall']=(-x.raw_signed).clip(lower=0)
 x['random_level']=x.P1
 x['raw_sq']=x.raw_signed**2
 x['punc']=x.P1*(1-x.P1)
 x['sjs']=x.raw_js*np.sign(x.raw_signed)
 x['tv']=0.
 for z in map(json.loads,open(tag+'.jsonl')):
    if z['g1']['p'] is None:continue
    for v in z['arr']:
        k=8*z['i']+v['j']; assert x.at[k,'uid']==z['uid']
        x.at[k,'tv']=np.abs(np.array(v['raw']['p'])-z['g1']['p']).sum()*.5
 ms=['raw_gate','raw_positive','raw_soft','raw_surplus','raw_odds','raw_signed','abs','fall','raw_entropy','posent','raw_js','clean_js','posjs','sjs','tv','raw_sq','crop','depend','raw_weighted','punc']
 h=half(x,ms)
 rm=set(i['uid'] for i in json.load(open('inputs.json'))[tag[-3:]]['token_differences'])
 h.to_csv(tag+'_uncertainty_half.csv',index=False)
 z=x[(x.crop==1)&x.mc].copy()
 z['rise']=z.R>z.U;z['harm']=z.R<z.U;z['beat']=z.R>z.Cbar
 h=h[h.mc].copy();h['harm']=h.L<0
 a=[]
 for key,v in [('mc',h),('decisive',h[h.change]),('strict',h[h.strict]),('allcrop',h[h.allcrop]),('tokens',h[~h.uid.isin(rm)]),('direction_allcrop',h[h.change & h.allcrop])]:
    a+=stats(v,key,'guide',ms,'raw_gate')
    if key in ('mc','decisive'):
        a+=stats(v,key,'guide',ms,'raw_gate','source')
        a+=stats(v,key+'_ref','guide',ms,'abs')
 if len(h):
    for lab in ['change','both','harm']:a+=stats(h,'mc',lab,ms,'raw_gate')
    for lab in ['rise','harm','beat']:
        a+=stats(z,'actions',lab,ms,'raw_gate')
        a+=stats(z,'actions',lab,ms,'raw_gate','fam')
    a+=stats(z[z.R!=z.U],'decisive_action','rise',ms,'raw_gate')
    a+=stats(z[z.R!=z.U],'decisive_action','rise',ms,'raw_gate','fam')
 pd.DataFrame(a).to_csv(tag+'_uncertainty.csv',index=False)
 q=x[x.mc].sort_values(['uid','j'])
 n=q.uid.nunique(); mat=np.zeros((8,70))
 for j,v in enumerate(itertools.combinations(range(8),4)):mat[list(v),j]=.25
 grid=lambda k:q[k].values.reshape(n,8)
 label=(grid('R')-grid('C'))@(.25-mat)
 out=[]
 for m in ms:
    f=grid(m)@mat
    for k,keep in [('mc',np.ones_like(label,dtype=bool)),('decisive',label!=0)]:
        v=rankdata(np.where(keep,f,np.nan),axis=0,nan_policy='omit')
        num=(label>0).sum(0);au=(np.nansum(v*(label>0),axis=0)-num*(num+1)/2)/(num*(keep.sum(0)-num))
        out.append(dict(tag=tag,key=k,signal=m,mean=au.mean(),p10=np.quantile(au,.1),p90=np.quantile(au,.9)))
 pd.DataFrame(out).to_csv(tag+'_mc70.csv',index=False)
 print(tag,'MC',n,len(z),len(h),sum(h.guide),sum(h.harm))
if __name__=='__main__':
 for t in sys.argv[1:]:run(t)
