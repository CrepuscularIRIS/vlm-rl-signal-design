from regrade import *
t,x=process('sft',Path('continuation/partial'))
q=read_l().merge(t)
rows=[]
for r in q.itertuples():
 d=json.load(open(old/'read'/(r.id+'.json')))
 z=json.load(open(Path('continuation/partial/sft')/(r.id+'.json')))
 keys=set(z['keys'])
 assert [m['key']for m in d['meta']]==z['keys']
 for w in ['old','new']:
    arr=d['res'] if w=='old' else z['res']
    for v in arr:
        if v['key'] not in keys or (w=='new' and v['arm']!='force'):continue
        k=r.k+int(v['key']!='stop')
        h=v if w=='old' else v['trace'][0]
        zz,err=parse(dict(h,pre=True),k,True)
        if v['key']=='stop':continue
        rows.append((w,k,r.fam,r.id,v['key'],len(h['ids']),int(bool(err) or h['finish']!='stop'),int(not err and judge('G2',zz.get('answer'),r.gold)),g.txt(h)[:80]))
u=pd.DataFrame(rows,columns=['mode','k','fam','id','key','length','bad','y','txt'])
print(u.groupby(['mode','k'])[['length','bad','y']].mean())
m=u.groupby(['mode','id','key'])[['y','bad','length']].mean().unstack(0)
print('pair',len(m),m.corr().round(3))
print(q[q.gate_pick&(q.y==1)&(q.k<4)][['L','force','free']].corr())
print(u.groupby('mode').size())
print(m[(m.bad.old==1)&(m.bad.new==0)].shape)
print('max changes')
v=u.groupby(['mode','fam'])[['bad','length','y']].mean().unstack(0)
v['dist']=v.bad.old-v.bad.new;print(v.nlargest(5,'dist').reset_index(drop=True).round(3))
