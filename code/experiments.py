import warnings
import sys, json, numpy as np
d=json.load(open(sys.argv[1] if len(sys.argv)>1 else 'data/CADA-RRE.json'))
C=np.array([[v['num_tp'],v['num_fp'],v['num_fn'],v['num_tn']] for v in d.values()],float)
U=np.unique(C,axis=0)
def xy(C): return np.c_[C[:,1]/C[:,0], C[:,2]/C[:,0]]  # FP/TP, FN/TP (needs TP>0)
def thetas(P):
    i,j=np.triu_indices(len(P),1); dx=P[i,0]-P[j,0]; dy=P[i,1]-P[j,1]
    m=dx*dy<0
    return np.sort(-dx[m]/dy[m])
def bstar(P):
    t=thetas(P); return np.median(t) if len(t) else np.nan
def key(P,b2): return P[:,0]+b2*P[:,1]
def signs(P,b):
    """pairwise order under beta^2=b; exact ties give 0"""
    i,j=np.triu_indices(len(P),1); k=key(P,b); d=k[i]-k[j]
    return np.where(np.abs(d)<=1e-9*(1+np.abs(k[i])),0,np.sign(d))
def reversals(P,a,b): return int(np.sum(signs(P,a)*signs(P,b)<0))
rng=np.random.default_rng(7); PI=0.2
warnings.filterwarnings("ignore")
def rates(n,kind):
    if kind=="uniform": f=rng.random(n)*PI; t=PI+rng.random(n)*(1-PI)
    else:  # correlated field: skill d and threshold c (binormal)
        from math import erf
        Phi=np.vectorize(lambda z:.5*(1+erf(z/2**.5)))
        d=rng.normal(2.2,.4,n); c=rng.normal(1.4,.4,n); f=Phi(-c); t=Phi(d-c)
    return f,t
def P_of(f,t): return np.c_[(1-PI)*f/(PI*t), (1-t)/t]
def pareto(P):
    return np.array([not np.any(np.all(P<=p,1)&np.any(P<p,1)) for p in P])
def pb(P):
    q=bstar(P[pareto(P)]); return 1.0 if np.isnan(q) else q
def opt(P,b):
    t=thetas(P); return 1-abs(np.sum(t<b)-len(t)/2)/len(t)

print("== E2 adding one entry")
viol=0
for kind in ("uniform","binormal"):
  for n in (10,20,50,100):
    any_=[];fr=[];win=[]
    for _ in range(1000):
        P=P_of(*rates(n,kind)); Q=np.vstack([P,P_of(*rates(1,kind))])
        a,b=bstar(P),bstar(Q)
        rev=reversals(P,a,b); ka,kb=key(P,a),key(P,b); i=np.triu_indices(n,1)
        r=len(thetas(Q))-len(thetas(P)); viol+=rev>r//2
        any_.append(rev>0); fr.append(rev/len(i[0])); win.append(np.argmin(ka)!=np.argmin(kb))
    print(kind,n,"any %.2f meanfrac %.4f p99 %.3f winner %.3f"%(np.mean(any_),np.mean(fr),np.quantile(fr,.99),np.mean(win)))
print("bound violations",viol)

print("== E3 runner-up adds k dummies to overtake the winner (greedy, 200 candidates)")
def attack(rule,mode,n=20,k=5,T=200):
    ok={1:0,3:0,5:0}
    for _ in range(T):
        f,t=rates(n,"binormal"); P=P_of(f,t); b=rule(P)
        o=np.argsort(key(P,b)); w,me=o[0],o[1]
        # candidate dummies the runner-up can really produce
        if mode=="degraded":   # randomly corrupted outputs: fpr up, tpr down
            u=rng.random((200,2)); cf=f[me]+u[:,0]*(1-f[me])*rng.choice([.05,.3,1],200); ct=t[me]*(1-u[:,1]*rng.choice([.05,.3,1],200))
        else:                  # other thresholds of the same model (concave ROC curve)
            a=np.log(t[me])/np.log(f[me]); cf=np.exp(rng.uniform(np.log(1e-4),0,200)); ct=cf**a
        C_=P_of(cf,ct); Q=P; done=False
        for step in range(1,k+1):
            best=None
            for c in C_:
                R=np.vstack([Q,c]); q=rule(R); s=key(P,q); m=s[me]-s[w]
                if best is None or m<best[0]: best=(m,R)
            Q=best[1]
            if best[0]<0 and not done:
                done=True
                for kk in ok:
                    if step<=kk: ok[kk]+=1
            if done: break
    return {kk:v/T for kk,v in ok.items()}
for name,rule in (("median (paper)",bstar),("Pareto-front median",pb)):
    for mode in ("degraded","thresholds"):
        print(name,mode,attack(rule,mode))

print("== E4 cost and stability of alternatives")
for n in (20,50):
    res={k:([],[]) for k in ("paper","pareto","frozen-half","F1")}
    for _ in range(1000):
        f,t=rates(n,"binormal"); P=P_of(f,t); Q=np.vstack([P,P_of(*rates(1,"binormal"))])
        frozen=bstar(P[:n//2]); frozen=1.0 if np.isnan(frozen) else frozen
        for name,a,b in (("paper",bstar(P),bstar(Q)),("pareto",pb(P),pb(Q)),("frozen-half",frozen,frozen),("F1",1,1)):
            res[name][0].append(opt(P,a)); res[name][1].append(reversals(P,a,b)>0)
    for name,(o,r) in res.items(): print(n,name,"optimality %.3f (p5 %.3f) reversal %.2f"%(np.mean(o),np.quantile(o,.05),np.mean(r)))
V=U[U[:,0]>0]; P=xy(V); b0=bstar(P)
print("== E1 CADA-RRE: beta*",np.sqrt(b0),"swapping pairs",len(thetas(P)))
B=[bstar(P[rng.integers(0,len(P),len(P))]) for _ in range(5000)]
print("resampling methods, beta 95% interval",np.sqrt(np.nanquantile(B,[.025,.975])))
T=[]; fl=[]
for _ in range(3000):   # methods resampled independently; per-case predictions are not available
    R=np.array([rng.multinomial(int(c.sum()),c/c.sum()) for c in V],float); R[:,0]=np.maximum(R[:,0],.5)
    q=bstar(xy(R)); T.append(q); fl.append(reversals(P,b0,q)/(len(P)*(len(P)-1)/2))
print("resampling test cases, beta 95% interval",np.sqrt(np.nanquantile(T,[.025,.975])),"mean reversed pairs",np.mean(fl))
L=[bstar(np.delete(P,k,0)) for k in range(len(P))]
print("leave-one-out beta range",np.sqrt([min(L),max(L)]),"max reversed pairs",max(reversals(np.delete(P,k,0),b0,L[k]) for k in range(len(P))))
for name,b in (("paper",bstar(P)),("pareto",pb(P)),("F1",1)): print("CADA",name,np.sqrt(b),opt(P,b), "front",pareto(P).sum())
