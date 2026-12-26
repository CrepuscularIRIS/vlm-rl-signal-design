from audit import *
def case(u,m,ids):
 x=D[u][m];print(u,m,Q[u]['question'][:550],Q[u]['answer'],[(k,z['n'],z['a']) for k,z in D[u].items()])
 for k in set(ids+[x['n']+1]):
  print(k,x['t'][k-1].split('<grounding>')[0].strip()[:360])
 im=Image.open(paths[B[u]['imgs'][0]]).convert('RGB')
 for k in ids:
  b=x['b'][k-1];v=im.crop(b);v.thumbnail((800,460));v.save(u.replace(':','_')+'_'+m+'_'+str(k)+'.png')
if __name__=='__main__':case(sys.argv[1],sys.argv[2],list(map(int,sys.argv[3:])))
