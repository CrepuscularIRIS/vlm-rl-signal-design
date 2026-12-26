from stats import *
import sys
def go(tag):
 x=pd.read_csv(tag+'_slots.csv',float_precision='round_trip').fillna(0)
 x['abs']=x.raw_signed.abs()
 x['punc']=x.P1*(1-x.P1)
 x['posjs']=x.raw_js*(x.raw_signed>0)
 x['which']=x.j//4
 h=pd.read_csv(tag+'_half.csv')[['uid','which','L','J','strict']]
 x=x.merge(h,on=['uid','which'],validate='m:1')
 x['diff']=x.R-x.C
 x['L7']=(x.groupby('uid')['diff'].transform('sum')-x['diff'])/7
 assert np.allclose(x.L,(x.groupby('uid')['diff'].transform('sum')-x.groupby(['uid','which'])['diff'].transform('sum'))/4)
 x=x[x.crop==1].copy()
 x['guide']=x.L>0;x['change']=x.L!=0;x['harm']=x.L<0;x['both']=(x.L>0)&(x.J>0)
 x['guide7']=x.L7>0;x['change7']=x.L7!=0
 out=[]
 m=['raw_gate','raw_positive','raw_odds','raw_surplus','raw_signed','raw_soft','abs','depend','raw_weighted']
 for name,q,ms in [('all',x,m),('mc',x[x.mc],m+['punc','raw_js','raw_entropy','posjs'])]:
    for lab in ['guide','change','harm','both','guide7']:
        out+=stats(q,name,lab,ms,'raw_gate')
    out+=stats(q[q.change],name+'_decisive','guide',ms,'raw_gate')
    out+=stats(q[q.change7],name+'_decisive','guide7',ms,'raw_gate')
    out+=stats(q[q.strict],name+'_strict','guide',ms,'raw_gate')
    out+=stats(q,name,'guide',ms,'raw_gate','source')
 pd.DataFrame(out).to_csv(tag+'_single.csv',index=False)
if __name__=='__main__':
 for tag in sys.argv[1:]:go(tag)
