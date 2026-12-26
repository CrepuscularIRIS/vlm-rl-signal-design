from echo import *
def table(f,query,cols):
 t=read(f+'.csv').query(query)
 print(f);print(t[cols.split()].round(3).to_string(index=False))
if __name__=='__main__':
 table('paired_auc','scope=="old_open" and match=="all" and target=="mis" and score=="echoG"','reader y n_free pos_force pos_free forced flo fhi free rlo rhi delta dlo dhi')
 table('ordered/paired_auc','scope=="old_open" and match=="all" and target=="mis" and score=="echoG"','reader y forced free delta')
 table('paired_summary','scope=="old_open" and metric in ["L","mis","tie"]','reader y metric forced free rlo rhi')
 table('paired_repeat','scope=="old_open" and label in ["cross","freep","freer"]','reader y label n both_dec same flip same_half')
 table('matched','scope=="old_open" and score=="echoG" and base=="one" and metric in ["L","mis"]','reader y metric free rlo rhi')
 table('depth','seg=="open" and side=="both"','model arm slots more additional err strict')
 table('paired_picks','arm=="free"','reader y score mis d_mis lo hi')
 table('sensitivity','scope.str.startswith("old_open") and y==1 and score=="echoG" and match=="all" and target=="mis" and reader=="sft"','scope forced free delta')
 table('deep_auc','group=="gain" and match=="uid" and score in ["p","u","cont","locate","commit","dp","odds","gate_pick","k"]','score pairs families auc lo hi')
 table('deep_counts','group=="gain" or pick=="all" and group in ["instant","placebo","paired","pooled"]','group pick n families pos neg mean S QC')
 d=read('deep_auc.csv').query('score in ["p","u","dp","cont","gate_pick","odds"] and match=="uid"')
 print(d.pivot(index='group',columns='score',values='auc').round(3))
 table('actions','name=="open" and label in ["actor_free","actor_free_b"]','label score families pairs rank lo hi')
