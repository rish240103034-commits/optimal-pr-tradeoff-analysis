"""Experiments on the optimal precision/recall ranking tradeoff (median-voter view, breakdown point, robust variants).
usage: python tradeoff_experiments.py mteb_pair_precision_recall.csv [structure|breakdown|attack]
Coordinates: x=FP/TP=(1-Pr)/Pr, y=FN/TP=(1-Re)/Re.  F_beta ranks by x+c*y (smaller is better), c=beta^2 = FN-to-FP cost ratio."""
import sys, csv, numpy as np, warnings; warnings.filterwarnings("ignore")
TASKS=("SprintDuplicateQuestions","TwitterSemEval2015","TwitterURLCorpus")
def load(path,t):
    V=np.array([(float(r['precision']),float(r['recall'])) for r in csv.DictReader(open(path)) if r['task']==t])
    V=V[(V[:,0]>0)&(V[:,1]>0)]; return (1-V)/V
def pairs(P):                       # conflicting pairs (Pr and Re disagree) and the cost ratio at which they swap
    i,j=np.triu_indices(len(P),1); dx=P[i,0]-P[j,0]; dy=P[i,1]-P[j,1]; m=dx*dy<0
    return i[m],j[m],-dx[m]/dy[m]
def wmedian(T,w):
    o=np.argsort(T); c=np.cumsum(w[o]); return T[o][np.searchsorted(c,c[-1]/2)]
def rule_plain(P): return np.median(pairs(P)[2])                       # the paper's optimum (Eq. 12)
def rule_entry(P):                                                     # every entry gets one vote: pair weight 1/(d_i d_j)
    i,j,T=pairs(P); d=np.bincount(np.r_[i,j],minlength=len(P)).astype(float); return wmedian(T,1/(d[i]*d[j]))
GRID=np.exp(np.linspace(np.log(1/16),np.log(16),2001))                 # prior on c: log-uniform, beta in [1/4,4]
def rule_shrink(lam):
    def r(P):
        T=pairs(P)[2]; m=len(T); return wmedian(np.r_[T,GRID],np.r_[np.full(m,(1-lam)/m),np.full(len(GRID),lam/len(GRID))])
    return r
def opt(P,c): return 1-abs(np.mean(pairs(P)[2]<c)-.5)                  # 1 = equidistant from Pr and Re
def dummies(P,k,Tmax):                                                 # near "predict everything positive": recall~1, tiny precision
    X0=1e4*max(Tmax,1)*max(P[:,1].max(),1); a=np.arange(k); return np.c_[X0*(1+1e-3*a),(k-a)*1e-9]

def structure(path,rng=np.random.default_rng(3)):
    for t in TASKS:
        P=load(path,t); n=len(P); T=np.sort(pairs(P)[2]); m=len(T); I,J=np.triu_indices(n,1)
        s=lambda c: np.searchsorted(T,c)/m
        order=lambda c: np.sign(np.round((P[:,0]+c*P[:,1])[I]-(P[:,0]+c*P[:,1])[J],12))
        err=max(abs(np.sum(order(a)*order(b)<0)/m-(s(b)-s(a))) for a,b in [(.05,.3),(.3,1),(1,4),(.1,30)])
        c=np.exp(rng.normal(0,1.5,1001)); votes=sum(order(v) for v in c)
        print(t,"| isometry error %.0e | pairs where majority != median voter's ranking: %d"%(err,np.sum(np.sign(votes)!=order(np.median(c)))))
def breakdown(path):
    for t in TASKS:
        P=load(path,t); n=len(P); T=pairs(P)[2]; m=len(T); p=m/(n*(n-1)/2); Tmax=T.max()
        kp=next(k for k in range(1,5*n) if k*n+k*(k-1)/2>=m)
        print(f"{t}: n={n} conflict share p={p:.2f} | predicted min dummies {kp} ({kp/(n+kp):.1%}); limit 1-1/sqrt(1+p)={1-1/np.sqrt(1+p):.1%}")
        k1=next(k for k in range(1,n+1) if rule_plain(np.vstack([P,dummies(P,k,Tmax)]))>Tmax)
        k2=next(k for k in range(1,n+1,2) if rule_entry(np.vstack([P,dummies(P,k,Tmax)]))>Tmax)
        print(f"   simulated hijack: plain k={k1} ({k1/(n+k1):.1%}) | entry-normalised k={k2} ({k2/(n+k2):.1%})")
        print("   beta with 100%% dummies: shrink0.5 = %.2f (prior cap 4)"%(rule_shrink(.5)(np.vstack([P,dummies(P,n,Tmax)]))**.5))
        print("   optimality: plain %.3f | entry %.3f | shrink.3 %.3f | shrink.5 %.3f | F1 %.3f"%tuple(opt(P,c) for c in (rule_plain(P),rule_entry(P),rule_shrink(.3)(P),rule_shrink(.5)(P),1.0)))
        F1=2/(2+P[:,0]+P[:,1]); o=np.argsort(-F1); top=P[o[:20]]; I,J=np.triu_indices(20,1); b0=rule_plain(P); out=[]
        for q in (1,.5,.25,.1):
            bq=rule_plain(P[o[:int(q*n)]]); k=lambda b:(top[:,0]+b*top[:,1])
            rev=np.sum(np.sign(np.round(k(b0)[I]-k(b0)[J],12))*np.sign(np.round(k(bq)[I]-k(bq)[J],12))<0); out.append(f"top {q:.0%}: beta*={bq**.5:.2f}, {rev}/190 top-20 pairs reordered")
        print("   drift: "+"; ".join(out))
def attack(path,K=25,NC=100,rng=np.random.default_rng(5)):
    for t in TASKS[:2]:
        P=load(path,t); n=len(P)
        for name,rule in (("plain",rule_plain),("entry-normalised",rule_entry),("shrink0.5",rule_shrink(.5))):
            b=rule(P); o=np.argsort(P[:,0]+b*P[:,1]); w,me=o[0],o[1]; x,y=P[me]; tpr=1/(1+y)
            cy=y+rng.exponential(1,4000)*rng.choice([.01,.1,1],4000); cx=x+rng.exponential(1,4000)*rng.choice([.01,.1,1],4000)
            C=np.c_[cx,cy][cx/(1+cy)>=x*tpr]; Q=P; won=None   # dummies are corrupted copies of the runner-up's own outputs
            for step in range(1,K+1):
                best=None
                for c in C[rng.choice(len(C),NC,replace=False)]:
                    R=np.vstack([Q,c]); q=rule(R); mg=(P[me,0]+q*P[me,1])-(P[:,0]+q*P[:,1]).min()
                    if best is None or mg<best[0]: best=(mg,R)
                Q=best[1]
                if best[0]<=1e-15: won=step; break
            print(f"{t} | {name}: runner-up reaches first place with {won if won else 'not within %d'%K} corrupted-copy dummies")
if __name__=="__main__":
    path=sys.argv[1]; {"structure":structure,"breakdown":breakdown,"attack":attack}[sys.argv[2]](path)
