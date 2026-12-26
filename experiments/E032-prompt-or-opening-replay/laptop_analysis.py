"""E032: free analyses of runs that already exist, made on the laptop on 2026-12-26 before E032 was pre-registered.

Exploratory: many looks at few problems, no correction, nothing decided here. Reads the runs of E013, E015, E024 and
E026 (development problems, and E026's own 150 for the 8B).

    python experiments/E032-prompt-or-opening-replay/laptop_analysis.py"""
import json, numpy as np
from pathlib import Path
R=str(Path(__file__).resolve().parents[2])+"/runs/"
L=lambda p:[json.loads(l) for l in open(R+p+"/results.jsonl")]
by=lambda p:{r['id']:r for r in L(p)}
E13,E15="E013-mathverse-image-cutoff-timing/","E015-image-need-by-step-and-layer/"
E24,E26="E024-protect-the-opening-gate/","E026-second-model-8b/"
full=by(E13+"full"); fv=by(E13+"fastv33"); i0=by(E13+"img-f0")
D=by(E15+"dstp"); M=by(E15+"map")
s24,m24=by(E24+"sched256"),by(E24+"fastv-matched")
P=lambda r:{p['pass']:p for p in r['passes']}
ids=[i for i in full if D[i].get('eligible') and M[i].get('eligible')]
CAP=8192
ok=lambda r:bool(r['correct']) and r['output_tokens']<=CAP
rng=np.random.default_rng(0)
def boot(f,n,B=4000):
    x=[f(rng.integers(0,n,n)) for _ in range(B)]; return np.nanpercentile(x,[2.5,97.5])
print("n",len(ids))
print("== 1. does replay KL predict which problems lose their answer? (among those full solves)")
for name,kl,arm in [("fastv33",lambda i:P(D[i])['fastv33']['kl_all'],fv),("img-0",lambda i:P(M[i])['img@0/all']['kl_all'],i0),
                    ("fastv33 answer KL",lambda i:P(D[i])['fastv33'].get('kl_ans'),fv)]:
    S=[i for i in ids if ok(full[i]) and kl(i) is not None]
    k=np.array([kl(i) for i in S]); lost=np.array([not ok(arm[i]) for i in S])
    if 0<lost.sum()<len(S):
        auc_=lambda m:float((np.sign(k[m][:,None]-k[~m][None])/2+.5).mean()); auc=auc_(lost); pr=np.random.default_rng(1); pv=np.mean([abs(auc_(pr.permutation(lost))-.5)>=abs(auc-.5)-1e-12 for _ in range(5000)])
        print(f"{name:20s} solved {len(S)} lost {lost.sum()} AUC {auc:.3f} p {pv:.4f} median KL lost {np.median(k[lost]):.4f} kept {np.median(k[~lost]):.4f}")
print("== 2. after step 256: a third kept vs nothing kept vs prompt also pruned (same steps, same text)")
S=[i for i in ids if D[i]['T']>256+64]
def seg(p): 
    s=p['kl_seg']; return s
g=lambda i,src,name,sg:(P(src[i])[name]['kl_seg'].get(sg) if name in P(src[i]) else None)
for sg in ["256-1024","1024-end"]:
    T=[i for i in S if all(g(i,D,n,sg) is not None for n in("sched256","fastv33")) and g(i,M,"img@256/all",sg) is not None and g(i,M,"img@0/all",sg) is not None]
    a={n:np.array([g(i,src,n,sg) for i in T]) for src,n in((D,"fastv33"),(D,"sched256"),(M,"img@256/all"),(M,"img@0/all"),(M,"null"))}
    print(sg,"n",len(T),{k:round(float(v.mean()),5) for k,v in a.items()})
    r=lambda x,y,j:a[x][j].sum()/a[y][j].sum()
    for x,y in(("sched256","fastv33"),("img@256/all","fastv33"),("sched256","img@256/all"),("img@256/all","img@0/all")):
        lo,hi=boot(lambda j:r(x,y,j),len(T)); print(f"   {x} / {y}: {r(x,y,slice(None)):.3f} [{lo:.3f}, {hi:.3f}]")
print("== 3. schedule gain by length of a reference trace")
def thirds(ref,A,B,label):
    I=[i for i in ref if i in A and i in B]; L_=np.array([ref[i]['output_tokens'] for i in I]); o=np.argsort(L_)
    for t,j in enumerate(np.array_split(o,3)):
        d=np.array([ok(A[I[x]])-0-ok(B[I[x]]) for x in j]); lo,hi=boot(lambda q:d[q].mean(),len(d))
        print(f"{label} third {t+1} n {len(j)} T {L_[j].min()}-{L_[j].max()} sched {100*np.mean([ok(A[I[x]]) for x in j]):.0f} matched {100*np.mean([ok(B[I[x]]) for x in j]):.0f} diff {100*d.mean():+.1f} [{100*lo:.1f},{100*hi:.1f}]  +{(d>0).sum()}/-{(d<0).sum()}")
thirds(full,s24,m24,"4B dev (E024, 83)")
f26,s26,m26=by(E26+"full"),by(E26+"sched256"),by(E26+"fastv-matched"); thirds(f26,s26,m26,"8B (E026)")
print("== 4. schedule gain by image size")
for ref,A,B,label in((s24,s24,m24,"4B"),(f26,s26,m26,"8B")):
    I=list(ref); n=np.array([ref[i]['visual_tokens'] for i in I]); o=np.argsort(n)
    for t,j in enumerate(np.array_split(o,3)):
        d=np.array([ok(A[I[x]])-0-ok(B[I[x]]) for x in j]); print(f"{label} third {t+1} vis {n[j].min()}-{n[j].max()} diff {100*d.mean():+.1f}  +{(d>0).sum()}/-{(d<0).sum()}")
print("== 5. what predicts that FastV loses the answer, and re-tokenising the stored texts")
S=[i for i in ids if ok(full[i])]
lost=np.array([not ok(fv[i]) for i in S]); T=np.array([full[i]['output_tokens'] for i in S]); nv=np.array([full[i]['visual_tokens'] for i in S])
auc=lambda k,m:float((np.sign(k[m][:,None]-k[~m][None])/2+.5).mean())
F=lambda f:np.array([f(P(D[i])['fastv33']) for i in S],float)
for n,k in [("trace length",T.astype(float)),("image tokens",nv.astype(float)),("KL all",F(lambda p:p['kl_all'])),("KL 0-64",F(lambda p:p['kl_seg']['0-64'])),("KL 64-256",F(lambda p:p['kl_seg']['64-256'])),("KL 256-1024",F(lambda p:p['kl_seg']['256-1024']))]:
    print(f"{n:14s} AUC {auc(k,lost):.3f}")
# KL within matched length: compare only pairs whose lengths are within a factor 1.5
k=F(lambda p:p['kl_all']); a=[(k[x]>k[y])+.5*(k[x]==k[y]) for x in np.where(lost)[0] for y in np.where(~lost)[0] if abs(np.log(T[x]/T[y]))<np.log(1.5)]
print("pairs of similar length",len(a),"AUC",np.mean(a))
# does the replay predict the schedule's gain (E024)?
J=[i for i in ids if ok(s24[i])!=ok(m24[i])]
g=np.array([P(D[i])['fastv-matched']['kl_all']-P(D[i])['sched256']['kl_all'] for i in J]); w=np.array([ok(s24[i]) for i in J])
print("discordant",len(J),"schedule wins",w.sum(),"AUC of replay gain",auc(g,w))
# re-tokenising the stored text
from transformers import AutoTokenizer
import gzip
tok=AutoTokenizer.from_pretrained("Qwen/Qwen3-VL-4B-Thinking",local_files_only=True)
o={j['id']:j['text'] for j in map(json.loads,gzip.open(R+E13+"full/outputs.jsonl.gz","rt"))}
d=np.array([len(tok(o[i],add_special_tokens=False)['input_ids'])-full[i]['output_tokens'] for i in full]); cap=np.array([full[i]['hit_cap'] for i in full])
print("retokenised minus stored length: finished",np.unique(d[~cap],return_counts=True),"capped",np.unique(d[cap],return_counts=True)); print(repr(o['mathverse-2574'][-60:]))
