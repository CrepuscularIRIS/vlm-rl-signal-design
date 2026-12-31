import re

def leakage(text, answer, choices):
    s=re.sub(r'\[?(?:observation[_ ]?\d+|original_image)\]?', '', text,flags=re.I)
    if re.search(r'\b(?:option|choice|answer)\s*[(\[:]?\s*[A-J]\b|\([A-J]\)|\b[A-J]\s+is (?:the )?(?:correct|answer)',s,re.I): return 'option'
    if re.search(r'\d|\b(?:one|two|three|four|five|six|seven|eight|nine|ten)\b',s,re.I): return 'numeric'
    if re.search(r'\b(?:yes|no|correct|incorrect|answer is|therefore|thus|conclude[ds]?|confirms?|matches the requested)\b',s,re.I): return 'judgment'
    candidates=list(choices or []) if choices else [answer]
    if any(len(str(v).strip())>1 and re.search(r'(?<!\w)'+re.escape(str(v).strip().rstrip('.'))+r'(?!\w)',s,re.I) for v in candidates): return 'answer_text'
    if re.search(r'(?:^|[;:.])\s*[A-J]\s*[.!;:]?(?:\s*$)',s): return 'option'
    return None
