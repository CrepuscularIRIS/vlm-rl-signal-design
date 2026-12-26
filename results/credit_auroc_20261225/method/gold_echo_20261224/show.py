from echo import *
m=['G','Log','Odds','upG','upLog','upOdds','amountG','amountLog','amountOdds','echoG','echoLog','echoOdds','prevG','prevLog','prevOdds','riskG','riskLog','riskOdds','riskLagG','riskLagOdds','riskLagUOdds','riskPosOdds','riskPosUOdds','u','b','p','gate']
def table(file,scope,targets):
 d=read(file+'.csv')
 a=d[d.scope.isin(scope)&(d['match']=='all')&d.target.isin(targets)&d.score.isin(m)]
 print(a.pivot(index='score',columns=['scope','target'],values='auc').round(3).to_string())
table('f4',['win','fail'],['im_mis','next_up','delayed','im_gain','net_mis'])
table('guide',['win_all','fail_all','win_gate','fail_gate'],['mis','change','big'])
a=read('mass.csv')
print(a.query("panel=='old' and label=='L' and metric in ['L','mis']").pivot(index='score',columns=['y','metric'],values=['value','delta','dlo','dhi']).round(3).to_string())
print(read('ledger.csv').query("arm=='delay'").round(4).to_string(index=False))
