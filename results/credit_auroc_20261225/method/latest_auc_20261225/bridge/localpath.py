import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'dev152'))
from project import cases
from project import build
paths=build.__globals__["paths"]
