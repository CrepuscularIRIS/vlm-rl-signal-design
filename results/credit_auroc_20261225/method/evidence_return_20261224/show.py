import pandas as pd,sys
for tag in sys.argv[1:]:
 x=pd.read_csv(tag+'_uncertainty.csv')
 sig=['raw_gate','raw_positive','raw_surplus','raw_odds','abs','raw_entropy','raw_js','posjs','sjs','crop','depend','tv','fall','punc']
 print(tag,x.query('match=="all" and panel in ["mc","decisive","actions","decisive_action"] and target in ["rise","guide","harm","change","both"] and signal in @sig').pivot(index='signal',columns=['panel','target'],values='auc').round(3).to_string())
 print(x.query('panel in ["mc","decisive","mc_ref"] and target=="guide" and match=="all" and signal in ["abs","raw_js","raw_positive"]').loc[:,['panel','signal','auc','lo','hi','diff','dlo','dhi']].round(3).to_string(index=False))
