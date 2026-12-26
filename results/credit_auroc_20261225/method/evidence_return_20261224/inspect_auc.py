import pandas as pd,sys
for tag in sys.argv[1:]:
 x=pd.read_csv(tag+'_auc.csv')
 sig=['raw_gate','raw_positive','raw_odds','raw_surplus','raw_soft','raw_weighted','clean_positive','clean_odds','depend','crop','Lc','raw_entropy','raw_js']
 print(tag,x.query('match=="all" and panel in ["half","changed","strict","allcrop","mc","fold0","fold1"] and target=="guide" and signal in @sig').pivot(index='signal',columns='panel',values='auc').round(3).to_string())
 print(x.query('panel=="half" and target=="guide" and match=="all" and signal in @sig')[['signal','auc','lo','hi','diff','dlo','dhi']].round(3).to_string(index=False))
 print(pd.read_csv(tag+'_70splits.csv')[['signal','avg','p10','p90']].round(3).to_string(index=False))
 print(pd.read_csv(tag+'_heldout_supply.csv').query('target=="L"').round(3).to_string(index=False))
