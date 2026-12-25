"""Contract-level shared miscalibration. One contract = one MMLU subject.
gap_b = mean(confidence - correct); sigma = SD of the true gap across contracts, sampling noise removed."""
import numpy as np,pandas as pd
from scipy import stats
from scipy.optimize import brentq,minimize
def conf(L): e=np.exp(L-L.max(1,keepdims=True)); return e.max(1)/e.sum(1)
def recal(c,y,s):
    """leave-one-subject-out logistic recalibration: the agent is calibrated on average using only other subjects"""
    x=np.log(np.clip(c,1e-6,1-1e-6)/(1-np.clip(c,1e-6,1-1e-6))); out=np.empty_like(c)
    def fit(x,y):
        X=np.c_[np.ones_like(x),x]; w=np.zeros(2)
        for _ in range(50):
            p=1/(1+np.exp(-X@w)); g=X.T@(y-p); H=(X*(p*(1-p))[:,None]).T@X+1e-9*np.eye(2); d=np.linalg.solve(H,g); w+=d
            if abs(d).max()<1e-10: break
        return w
    for b in np.unique(s): k=s==b; w=fit(x[~k],y[~k]); out[k]=1/(1+np.exp(-(w[0]+w[1]*x[k])))
    return out
def sigma(d,s,level=.95):
    g=pd.DataFrame(dict(d=d,s=s)).groupby('s').d.agg(['mean','var','size']); m=g['mean'].values; v=(g['var']/g['size']).values; B=len(m)
    Q=lambda t:(lambda w:(w*(m-(w*m).sum()/w.sum())**2).sum())(1/(v+t))
    inv=lambda q:0. if Q(0)<=q else brentq(lambda t:Q(t)-q,0,10)
    a=(1-level)/2; t=inv(B-1); lo=inv(stats.chi2.ppf(1-a,B-1)); hi=inv(stats.chi2.ppf(a,B-1))
    w=1/(v+t); mu=(w*m).sum()/w.sum()
    return dict(sigma=t**.5,lo=lo**.5,hi=hi**.5,mean=mu,Q=Q(0),pval=stats.chi2.sf(Q(0),B-1),noise=np.sqrt(v.mean()),m=m,v=v,names=g.index.values)
def need(sig,a): return max(1/(1-a),sig/stats.norm.pdf(stats.norm.isf(a)))
def report(name,L,y,s,seed=0):
    c0=conf(L); R=[]; rng=np.random.default_rng(seed)
    for lab,c in (('raw',c0),('recalibrated',recal(c0,y,s))):
        r=sigma(c-y,s); nul=[sigma(c-y,rng.permutation(s))['sigma'] for _ in range(200)]
        p=pd.Series(c).groupby(s).mean().values; z=r['m']; cor=stats.pearsonr(p,z)
        R.append(dict(model=name,conf=lab,acc=y.mean(),meanconf=c.mean(),sigma=r['sigma'],lo=r['lo'],hi=r['hi'],bias=r['mean'],noise=r['noise'],null95=np.quantile(nul,.95),pval=r['pval'],skew=stats.skew(z),r_conf_gap=cor[0],p_conf_gap=cor[1],stake1=need(r['sigma'],.01),stake1_lo=need(r['lo'],.01),stake5=need(r['sigma'],.05)))
    return R

def effective(c,y,s,level=.95,rho=.5):
    """accuracy_b = a + lam*p_b - e_b. Returns lam, residual SD and sigma_eff = SD(e)/lam: what is left after ANY linear recalibration of contract-level confidence."""
    g=pd.DataFrame(dict(c=c,y=y,s=s)); g['d']=g.y-g.c; a=g.groupby('s').agg(p=('c','mean'),mu=('y','mean'),n=('y','size'),vd=('d','var')); B=len(a)
    p,mu=a.p.values,a.mu.values; X=np.c_[np.ones(B),p]
    ys=g.y.values
    G=g.groupby('s'); vy=G.y.var().values; vc=G.c.var().values; cyc=(g.assign(z=g.y+g.c).groupby('s').z.var().values-vy-vc)/2; n=a.n.values
    def fit(t,lam):
        # sampling variance of (ybar - lam*cbar) given the slope, from per-contract variances and covariance
        v=(vy+lam**2*vc-2*lam*cyc)/n; w=1/(v+t); W=X*w[:,None]; b=np.linalg.solve(W.T@X,W.T@mu); return b,(w*(mu-X@b)**2).sum(),v
    def Q(t):
        lam=1.
        for _ in range(30): b,q,v=fit(t,lam); lam=b[1]
        return q,b,v
    df=B-2; inv=lambda q:0. if Q(0)[0]<=q else brentq(lambda t:Q(t)[0]-q,0,10)
    al=(1-level)/2; t=inv(df); lo=inv(stats.chi2.ppf(1-al,df)); hi=inv(stats.chi2.ppf(al,df)); q,b,v=Q(t); lam=b[1]
    W=X*(1/(v+t))[:,None]; se=np.sqrt(np.linalg.inv(W.T@X)[1,1]); e=X@b-mu
    S,Lo,Hi=t**.5/lam,lo**.5/lam,hi**.5/lam
    u=rho*S*np.sqrt(2*np.pi); fl=stats.norm.sf(np.sqrt(-2*np.log(u))) if 0<u<1 else (0. if u==0 else np.nan)
    acc=y.mean(); 
    return dict(lam=lam,lam_se=se,sig_res=t**.5,sig_eff=S,lo=Lo,hi=Hi,skew=stats.skew(e),stake1=need(S,.01),stake1_lo=need(Lo,.01),stake1_hi=need(Hi,.01),stake5=need(S,.05),floor_rho=fl,k_cross=acc*(1-acc)/max(t,1e-12)),e
