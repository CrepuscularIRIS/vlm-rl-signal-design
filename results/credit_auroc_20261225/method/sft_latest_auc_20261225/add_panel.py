from pathlib import Path
s=Path('nine.py').read_text()
s=s[:s.index(' for off in range(0,len(z),8):')]+s[s.index(' for off in range(0,len(z),5):'):]
s=s.replace("'forced'","'pairs'").replace('if k==0 and tr[\'rep\']==1:continue',"if k==0 or k==tr['n']:continue").replace('stable_seed(20261226','stable_seed(20261228')
s=s.replace("sys.argv[2]","'both'")
Path('pre_f4.py').write_text(s)
