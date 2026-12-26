from frame import *
import sys
sys.path.insert(0,str(Path('../gold_location_20261224').resolve()))
import panel
x=build().query('hit==1').copy()
x['id']=[sha(f'loc24/{p}/{k}'.encode())[:16] for p,k in zip(x.path,x.k)]
x['sample']=x.chosen
x.loc[x[~x.chosen].sort_values('id').head(round(.25*sum(~x.chosen))).index,'sample']=True
x['incl']=np.where(x.chosen,1.,round(.25*sum(~x.chosen))/sum(~x.chosen))
orig=pd.read_csv('frame.csv')
held=json.loads(Path('../gold_location_20261224/panel.json').read_text())
old=panel.build().set_index(['path','k'])
for a in x[x['sample']&~x.id.isin(orig[orig['sample']].id)].sort_values('id').itertuples():
    t=json.load(gzip.open(C/'soft_anchor_s2_independent_20261208/traces'/a.file))[a.rep]
    box=t['boxes'][a.k]; w,h=t['boxes'][0][2:];assert box[2]-box[0]<w or box[3]-box[1]<h
    held.append(dict(id=a.id,uid=a.uid,rep=a.rep,k=a.k,fam=a.fam,file=a.file,state=old.loc[(a.path,a.k),'state'],box=box,trace=sha((C/'soft_anchor_s2_independent_20261208/traces'/a.file).read_bytes())))
print(len(x),x.path.nunique(),x['sample'].sum(),len(held),x.fam.nunique(),x[x['sample']].fam.nunique(),x[x['sample']].groupby('y').size())
assert len({t['id']for t in held})==len(held)
Path('cf_panel.json').write_text(json.dumps(held));x.to_csv('cf_frame.csv',index=False)
