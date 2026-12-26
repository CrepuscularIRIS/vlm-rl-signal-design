from stats import *
import sys
alltags=['a51','ia51','da51','b51','ib51','db51']
def compare():
 out=[]
 for prop in ('a51','b51'):
    a,b=[pd.read_csv(pre+prop+'_uncertainty_half.csv',float_precision='round_trip') for pre in ['i','d']]
    assert a[['uid','fam','L','J','mc','which','strict']].equals(b[['uid','fam','L','J','mc','which','strict']])
    z=a[a.mc].copy()
    for m in ['raw_gate','raw_positive','raw_odds','raw_js','abs','punc','raw_entropy','raw_surplus']:
        z['I']=z[m];z['D']=b.loc[z.index,m]
        for q,target,panel in [(z,'guide','mc'),(z,'change','change'),(z[z.change],'guide','decisive')]:
            row=stats(q,panel,target,['I','D'],'I')[-1]
            row.update(signal=m,proposal=prop)
            out.append(row)
 pd.DataFrame(out).to_csv('paired_DI.csv',index=False)
def summary(tags):
 rows=[]
 for t in tags:
    for f,panel,target,trial in [('auc','half','guide','all'),('auc','action','rise','rise'),('uncertainty','mc','guide','guide'),('uncertainty','mc','change','change'),('uncertainty','decisive','guide','direction'),('uncertainty','mc','harm','harm'),('uncertainty','strict','guide','strict'),('uncertainty','allcrop','guide','allcrop'),('single','mc','guide','one'),('single','mc_decisive','guide','one_direction'),('single','mc','change','one_change'),('uncertainty','actions','rise','mc_rise')]:
        x=pd.read_csv(t+'_'+f+'.csv')
        z=x[(x.panel==panel)&(x.target==target)&(x.match=='all')].copy()
        assert not z.empty
        z['tag']=t;z['trial']=trial
        rows.append(z)
 u=pd.concat(rows,ignore_index=True)
 u.to_csv('all_results.csv',index=False)
 d=u.pivot(index=['trial','signal'],columns='tag',values='auc')[tags]
 d.to_csv('comparison.csv')
 for trial in ['change','guide','direction','one','one_direction','one_change','all','rise']:
    print(trial)
    print(d.loc[trial].reindex(['raw_gate','raw_positive','raw_odds','raw_surplus','raw_entropy','raw_js','abs','punc']).dropna(how='all').round(3).to_string())
if __name__=='__main__':
 compare();summary(alltags)
