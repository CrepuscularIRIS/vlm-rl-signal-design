"""Additional contrasts. All scores frozen, no fitting."""
from state_value import *
def old_f4():
 x=read('../delay_credit_auc_20261222/f4_scores.csv').query('mc==1').copy()
 x['fam']=x.sha;x['path']=x.uid+'_'+x.rep.astype(str)
 x['u']=4*x.post*(1-x.post)
 x['u0']=4*x.pre*(1-x.pre)
 x['laterG']=x.groupby('path').dp.shift(-1)
 x['next_orig']=x.after1>x.after
 assert sum(x.next_orig)==162 and np.isclose(roc_auc_score(x[x.nextF.notna()].next_orig,x[x.nextF.notna()].dp),.4839734193296198)
 assert np.allclose(x.dp,x.post-x.pre)
 out=[]
 for name,d,label,cols in [('now',x,'now',fs+['pre','post','u0','u']),('after_to_after',x[x.nextF.notna()],'next_orig',fs+['pre','post','u0','u','laterG']),('future',x[x.nextF.notna()],'later',fs+['pre','post','u0','u','laterG']),('delayed',x[x.nextF.notna()],'late_only',fs+['pre','post','u0','u','laterG']),('caption',x.dropna(subset=['p_resid']),'now',fs+['gray','dual_gray','detail','p_resid','p_text'])]:
    for m in ['uid','path']:
        for r in fast(d,d[label].values.astype(bool),cols,m):
            out.append(dict(target=name,match=m,**r))
 t=pd.DataFrame(out);t.to_csv('f4_pairs.csv',index=False)
 print(t.query('match=="uid" and score in ["dp","odds","negH","laterG","p_resid"]').iloc[:,:10].round(3).to_string(index=False))
def old_checks():
 x=read('continue_k8.csv')
 for model,a in x.groupby('model'):
    e=[]
    for key in ['S','Y']:
        prob=a[key].values
        auc=roc_auc_score(np.tile([1,0],len(prob)),np.repeat(a.G.values,2),sample_weight=np.array([prob,1-prob]).T.ravel())
        e.append(round(auc,3))
    print(model,e)
    assert e=={'B':[.896,.835],'A':[.876,.821],'SFT':[.883,.838]}[model]
 t=read('k8_auc.csv').query('kind=="mc" and tag=="B" and score in ["G","U","H","horizon","commit","cont","locate","H_cost","HCminusG"]')
 print(t.assign(col=t.target+'_'+t['match']).pivot(index='score',columns='col',values='auc').round(3).to_string())
if __name__=='__main__':old_checks();old_f4()
