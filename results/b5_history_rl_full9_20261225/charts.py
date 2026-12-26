"""Generate the B5 benchmark graphics from aggregate CSVs. No model access."""
import csv
import json
import os
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from xml.sax.saxutils import escape

import cairosvg

root = Path(__file__).resolve().parent
cfg = json.loads((root/'provenance.json').read_text())
models, modes = cfg['models'], cfg['conditions']
boards = list(cfg['counts'])
labels = ['A51', 'B51', 'Immediate', 'Delay', 'Positive Delay']
names = ['VisualProbe Hard', 'O3Bench', 'V*', 'TreeBench', 'HRBench 4K',
         'HRBench 8K', 'MMStar', 'ChartQA', 'BLINK']
data = {}
for f in ('summary','benchmarks'):
    with (root/(f+'.csv')).open() as src:
        for r in csv.DictReader(src):
            data[r.get('bench','all'),r['model'],r['mode']] = r
assert len(data)==200

def fmt(v,n=2):
    return str(Decimal(str(v)).quantize(Decimal(1).scaleb(-n),rounding=ROUND_HALF_UP))

def metric(r,key):
    if key=='crops':
        return Decimal(r['crop_total'])/Decimal(r['n'])
    if key=='micro':
        return Decimal(r['hits'])*100/Decimal(r['n'])
    return Decimal(r[key])

ink,muted,rule = '#112D42','#50677B','#D7E1E9'
teal,plum,orange = '#006B61','#5245A0','#B34521'
def shade(start,end,t):
    a,b=bytes.fromhex(start[1:]),bytes.fromhex(end[1:])
    return '#'+bytes(round(x+(y-x)*t) for x,y in zip(a,b)).hex()

class Panel:
    def __init__(self,h):
        self.h=h
        self.content=[f'<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="{h}" viewBox="0 0 1040 {h}">']
        self.rect(0,0,1040,h,'#FFFFFF')
    def rect(self,x,y,w,h,c,r=0):
        self.content.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{c}"/>')
    def text(self,x,y,s,size=18,c=ink,b=False,pos='start'):
        font='Noto Sans CJK SC' if not str(s).isascii() else 'DejaVu Sans'
        weight=700 if b else 400
        self.content.append(f'<text x="{x}" y="{y}" text-anchor="{pos}" fill="{c}" font-size="{size}" font-weight="{weight}" font-family="{font}">{escape(str(s))}</text>')
    def save(self,name):
        target=root/'figures'/(name+'.png')
        code=''.join(self.content)+'</svg>'
        cairosvg.svg2png(bytestring=code.encode(),write_to=str(target),scale=float(os.environ.get('PLOT_SCALE','2')))

def matrix(board):
    main=board=='all'
    panel=Panel(362)
    for i,lbl in enumerate(labels):
        y=118+i*45
        panel.text(22,y+6,lbl,17,ink,True)
    panel.text(22,33,'九榜汇总' if main else names[boards.index(board)].replace('VisualProbe Hard','VP Hard'),16,ink,True)
    panel.text(22,74,'Step 51' if main else f"{cfg['counts'][board]:,} 题",16,muted)
    for k,key in enumerate(('macro','micro') if main else ('micro','crops')):
        x=179+432*k
        cost=key=='crops'
        title={'macro':'Macro  ·  九榜等权 (%)','micro':'Micro  ·  逐题等权 (%)' if main else '正确率 (%)','crops':'每题平均裁图次数'}[key]
        tone=plum if cost else teal
        panel.rect(x,16,5,20,tone,2)
        panel.text(x+13,33,title,20,tone,True)
        panel.text(x+407,32,'0 – 5 次' if cost else '越高越好',15,muted,False,'end')
        for j,lbl in enumerate(['Full','遮旧框','Latest','遮旧框']):
            center=x+j*103+50
            if j%2==0:
                panel.rect(x+j*103,49,202,36,'#F1F5F8',5)
            panel.text(center,73,('Full' if j==1 else 'Latest')+' 遮框' if j%2 else lbl,16,ink,True,'middle')
        values=[[metric(data[board,m,v],key) for v in modes] for m in models]
        best=max(max(row) for row in values)
        lo=min(min(row) for row in values)
        for i,row in enumerate(values):
            for j,val in enumerate(row):
                x0=x+103*j
                y=98+45*i
                if cost:
                    panel.rect(x0,y,99,40,'#F3F2FA',5)
                    panel.rect(x0+6,y+32,87,4,'#DFDDF0',2)
                    panel.rect(x0+6,y+32,87*float(val)/5,4,'#7768BE',2)
                    panel.text(x0+49.5,y+23,fmt(val,3),17,plum,val==lo,'middle')
                else:
                    # Within-panel color range. Numeric levels remain visible.
                    intensity=float((val-lo)/(best-lo)) if best>lo else 0
                    fill=teal if val==best else shade('#F2F7F7','#8AD3C3',intensity)
                    panel.rect(x0,y,99,40,fill,5)
                    panel.text(x0+49.5,y+27,fmt(val),19,'white' if val==best else ink,val==best,'middle')
    panel.rect(22,327,995,1,rule)
    panel.text(22,350,'两项指标分别着色。深绿标出各自的最高分，颜色深浅只在同一指标内比较。' if main else
               '绿色越深，榜内正确率越高。深绿标出最高分。紫条长度表示均裁，九榜统一按 0 到 5 次绘制。',15,muted)
    panel.save(board)

def delay():
    p=Panel(491)
    p.text(22,36,'Full 条件',19,ink,True)
    p.text(302,36,'正确率变化（百分点）',19,ink,True,'middle')
    p.text(550,36,'净增答对',18,ink,True,'middle')
    p.text(717,36,'每题少裁（次）',19,plum,True,'middle')
    p.text(965,36,'总计少裁',18,plum,True,'middle')
    for x in [302]:
        p.rect(x,67,1,363,rule if x!=302 else '#95A8B7')
    for x,label in [(197,'−4'),(302,'0'),(407,'+4'),(622,'0'),(812,'2')]:
        p.text(x,60,label,14,muted,False,'middle')
    net=total=n=0
    for i,board in enumerate(boards):
        a,d=(data[board,m,'full'] for m in models[2:4])
        gain=int(d['hits'])-int(a['hits'])
        saved=int(a['crop_total'])-int(d['crop_total'])
        net+=gain
        total+=saved
        n+=int(d['n'])
        diff=100*gain/int(d['n'])
        less=saved/int(d['n'])
        y=89+40*i
        c=teal if diff>=0 else orange
        p.text(22,y+6,names[i],16,ink,True)
        p.rect(min(302,302+diff*26.25),y-8,abs(diff)*26.25,16,c,3)
        p.text(302+diff*26.25+(8 if diff>0 else -8),y+6,f'{diff:+.2f}',16,c,True,'start' if diff>0 else 'end')
        p.text(550,y+6,f'{gain:+d}',17,c,True,'middle')
        p.rect(622,y-8,190,16,'#F2F0FA',3)
        p.rect(622,y-8,less*95,16,'#8174C6',3)
        p.text(880,y+6,fmt(less,3),16,plum,True,'end')
        p.text(965,y+6,f'{saved:,}',17,plum,True,'middle')
    p.rect(22,438,995,1,rule)
    p.text(22,471,'九榜合计',18,ink,True)
    p.text(302,471,f'Micro {net*100/n:+.2f}',18,teal,True,'middle')
    p.text(550,471,f'{net:+d}',18,teal,True,'middle')
    p.text(880,471,fmt(total/n,3),18,plum,True,'end')
    p.text(965,471,f'{total:,}',18,plum,True,'middle')
    p.save('delay')

if __name__=='__main__':
    (root/'figures').mkdir(exist_ok=True)
    for board in ['all']+boards:
        matrix(board)
    delay()
