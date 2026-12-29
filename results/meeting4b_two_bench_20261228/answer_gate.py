"""Offline answer format sensitivity. Never extract candidates from reasoning or choose by gold."""
import re, unicodedata as ud
from decimal import Decimal,InvalidOperation

def final(text,finish,kind):
    if finish!='stop' or kind=='grounding':return ''
    if re.search(r'<(?:grounding|tool_call)\b',text,re.I):return ''
    if '<think>' in text and '</think>' not in text:return ''
    tail=text.rsplit('</think>',1)[-1].strip()
    m=re.fullmatch(r'<answer>\s*(.*?)\s*</answer>',tail,re.I|re.S)
    if m and not re.search(r'</?answer>',m[1],re.I):return m[1].strip()
    if '<' in tail or '>' in tail or '\n' in tail or len(tail)>100:return ''
    return re.sub(r'^(?:final answer|answer|答案)\s*[:：]\s*','',tail,flags=re.I).strip()

def norm(t):
    return ' '.join(ud.normalize('NFKC',str(t)).lower().split()).rstrip('。.!！').strip()

def option(t,question):
    opts=re.findall(r'^\(([A-Z])\)\s*(.+)$',question,re.M)
    m=re.fullmatch(r'\(?([a-z])\)?',norm(t))
    if m and m[1].upper() in dict(opts):return m[1].upper()
    matches=[k for k,v in opts if norm(t)==norm(v)]
    return matches[0] if len(matches)==1 else None

def chart(t,g):
    def num(x):
        x=ud.normalize('NFKC',x).strip()
        if re.fullmatch(r'[+-]?\d{1,3}(,\d{3})+(\.\d+)?%?',x):x=x.replace(',','')
        try:
            y=Decimal(x[:-1])/100 if x.endswith('%') else Decimal(x)
            return y if y.is_finite() else None
        except InvalidOperation:return None
    a,b=num(t),num(g)
    if a is not None and b is not None:return abs(a-b)<=abs(b)*Decimal('0.05')
    return bool(t and norm(t)==norm(g))

def blank(t,g):
    # A supplementary check for simple integer counts with optional Chinese classifiers.
    def n(x):return re.fullmatch(r'(\d+)(?:个|位|只|辆|人|艘|张|把|处|匹|份|架|根|名|条|头|面|棵|件|本|朵|颗|枚|块|组|杯|双|瓶|座|盏|支|台|顶|扇)?',norm(x))
    a,b=n(t),n(g)
    return bool(t and (norm(t)==norm(g) or a and b and a[1]==b[1]))
