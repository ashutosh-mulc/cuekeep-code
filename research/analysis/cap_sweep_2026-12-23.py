"""Exploratory (2026-12-23): accuracy at smaller token caps, read from finished greedy runs.
Run from the repo root: PYTHONPATH=src python research/analysis/cap_sweep_2026-12-23.py"""
import glob,random
from pathlib import Path
from cuekeep.eval.gate_analysis import load_rows
R=Path('runs')
def get(p):
    r=load_rows(p); r=r[0] if isinstance(r,tuple) else r
    return {x['id']:x for x in (r.values() if isinstance(r,dict) else r)}
def val(r): 
    v=r.get('score') if r.get('score') is not None else r.get('correct')
    return float(v or 0)
def at(r,B): return val(r) if (r['output_tokens']<=B and not r['hit_cap']) else 0.
def ci(d):
    g=random.Random(0);n=len(d);b=sorted(sum(d[g.randrange(n)] for _ in d)/n for _ in range(3000));return 100*b[75],100*b[2925]
def one(name,a,bs):
    A=get(a)
    for lab,b in bs:
        Bx=get(b);ids=[i for i in A if i in Bx]
        print(f'\n{name} {lab} n={len(ids)}')
        for B in(512,1024,2048,4096,8192):
            fa=[at(A[i],B) for i in ids];fb=[at(Bx[i],B) for i in ids];d=[y-x for x,y in zip(fa,fb)]
            ua=sum(A[i]['output_tokens']>B or A[i]['hit_cap'] for i in ids);ub=sum(Bx[i]['output_tokens']>B or Bx[i]['hit_cap'] for i in ids)
            l,h=ci(d);print(f'  cap {B:5d} full {100*sum(fa)/len(ids):5.1f} pruned {100*sum(fb)/len(ids):5.1f} diff {100*sum(d)/len(ids):6.1f} [{l:.1f},{h:.1f}] unfinished {ua}->{ub}')
        lost=[i for i in ids if val(A[i])>=.5 and val(Bx[i])<.5]
        print('  lost',len(lost),'of which at cap',sum(Bx[i]['hit_cap'] for i in lost),'forced-correct',sum(bool(Bx[i].get('forced_correct')) for i in lost))
e=R/'E013-mathverse-image-cutoff-timing'
one('MathVerse VD',e/'full',[(c,e/c) for c in('fastv33','img-f0')])
for m in 'ti':
  for d in('refcoco','textvqa','countbench','chartqa'):
    one(m+' '+d,R/'E016-where-what-floor'/f'{m}-{d}-full',[(c,Path(glob.glob(f'runs/E01[78]*/{m}-{d}-{c}')[0])) for c in('fastv','random') if glob.glob(f'runs/E01[78]*/{m}-{d}-{c}')])
