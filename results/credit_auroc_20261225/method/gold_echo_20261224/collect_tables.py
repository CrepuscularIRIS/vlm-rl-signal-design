from echo import *
def show():
 d=read('paired_auc.csv')
 for scope in ['old_open','open','old']:
    a=d.query('scope==@scope and match=="all" and score in ["u","echoG","G","Odds","b","riskOdds","riskLagOdds","echoOdds"]')
    p=a.pivot(index=['reader','y','score'],columns='target',values='free')
    for target in ['mis','nz']:
        p['F'+target]=a.query('target==@target').set_index(['reader','y','score']).forced
    print(scope,p.round(3).to_string())
 a=read('paired_summary.csv')
 print(a.query('scope=="old_open" and metric in ["L","mis","help","real_more","swap_more","real_bad","swap_bad"]').round(4).to_string(index=False))
 print(read('paired_picks.csv').round(4).to_string(index=False))
 print(read('depth.csv').query('seg=="open"').round(4).to_string(index=False))
 print(read('paired_repeat.csv').query('scope=="raw_open"').round(3).to_string(index=False))
if __name__=='__main__':show()
