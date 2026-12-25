"""Try to break the theorems numerically: a linear program over ALL contracts, the exact finite-audit contract,
and the small-deposit condition. Prints tables; takes a few minutes."""
import time

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog
from scipy import stats
from scipy.special import gammaln
OUT={}
def binpmf(k,mu):
    j=np.arange(k+1)[:,None]; mu=np.clip(mu,1e-12,1-1e-12)[None,:]
    return np.exp(gammaln(k+1)-gammaln(j+1)-gammaln(k-j+1)+j*np.log(mu)+(k-j)*np.log1p(-mu))
sig=.08
def trunc(d,c=.3,n=2401):
    z=np.linspace(-c,c,n); w=d.pdf(z); w=w/ (w.sum()*(z[1]-z[0])); return z,w
fam={'gaussian':stats.norm(0,sig),'logistic':stats.logistic(0,sig*np.sqrt(3)/np.pi),'laplace':stats.laplace(0,sig/np.sqrt(2)),
     'gumbel (right skew)':stats.gumbel_r(-.5772*sig*np.sqrt(6)/np.pi,sig*np.sqrt(6)/np.pi),'gumbel (left skew)':stats.gumbel_l(.5772*sig*np.sqrt(6)/np.pi,sig*np.sqrt(6)/np.pi),
     'student t3':stats.t(3,0,sig/np.sqrt(3)),'uniform':stats.uniform(-sig*np.sqrt(3),2*sig*np.sqrt(3)),
     'bimodal':None}
def dens(nm):
    if nm=='bimodal':
        z=np.linspace(-.3,.3,2401); w=.5*stats.norm.pdf(z,-.07,.04)+.5*stats.norm.pdf(z,.07,.04); return z,w/(w.sum()*(z[1]-z[0]))
    return trunc(fam[nm])
rho=.5
def floors(z,w,rho):
    dz=z[1]-z[0]; pr=w*dz
    # all contracts: decreasing rearrangement of score; J(a)=sup{-int phi h'}
    hp=np.gradient(w,dz); o=np.argsort(-(-hp/np.maximum(w,1e-300))); a=np.concatenate([[0],np.cumsum(pr[o])]); J=np.concatenate([[0],np.cumsum(-hp[o]*dz)])
    # edge jump at the upper end: mass-free slope h(z+)
    J=J+w[-1]; J[0]=w[-1]
    i=np.argmax(J>=rho); fa=a[i] if J.max()>=rho else np.nan
    # monotone contracts: concave envelope of a->h(t_a), including (0,0)
    A=np.concatenate([[0],np.cumsum(pr[::-1])]); H=np.concatenate([[0],w[::-1]])
    A2=np.concatenate([[0.0],A]);H2=np.concatenate([[0.0],np.concatenate([[w[-1]],w[::-1]])])
    s=np.where(A2>0,H2/np.maximum(A2,1e-300),0); 
    hull=[(0.,0.)]
    for x,y in zip(A2,H2):
        while len(hull)>1 and (hull[-1][1]-hull[-2][1])*(x-hull[-2][0])<=(y-hull[-2][1])*(hull[-1][0]-hull[-2][0]): hull.pop()
        if x==hull[-1][0]: 
            if y>hull[-1][1]: hull[-1]=(x,y) 
            continue
        hull.append((x,y))
    hx,hy=map(np.array,zip(*hull)); m=hy.argmax(); fm=np.interp(rho,hy[:m+1],hx[:m+1]) if hy.max()>=rho else np.nan
    return fa,fm
# LP over every contract that sees report r and j correct out of k (finite k) ; types p in [.35,.65] so p-z in [0,1]
def lp_k(z,w,k,rho,n=31,p0=.35,p1=.65,mono=False):
    P=np.linspace(p0,p1,n); d=P[1]-P[0]; dz=z[1]-z[0]
    F=np.array([binpmf(k,p-z)@(w*dz) for p in P])      # type x j
    N=k+1; R=[];C=[];V=[];b=[];row=0; jj=np.arange(N)
    for i in range(n):
        for r in range(n):
            if r==i: continue
            R+= [row]*(2*N); C+=list(r*N+jj)+list(i*N+jj); V+=list(-F[i])+list(F[i]); b.append(-rho*(P[r]-P[i])); row+=1
    if mono:
        for r in range(n):
            for j in range(k): R+=[row,row];C+=[r*N+j+1,r*N+j];V+=[1,-1];b.append(0);row+=1
    for i in range(n): R+=[row]*(N+1);C+=list(i*N+jj)+[n*N];V+=list(F[i])+[-1];b.append(0);row+=1
    A=sp.csr_matrix((V,(R,C)),shape=(row,n*N+1)); c=np.zeros(n*N+1);c[-1]=1
    s=linprog(c,A_ub=A,b_ub=b,bounds=[(0,1)]*(n*N+1),method='highs'); return s.fun if s.status==0 else np.nan
print('family | floor all, floor monotone | theorem bound at L=.3 : LP k=20,60,200 (all) , LP k=200 monotone')
for nm in fam:
    z,w=dens(nm); fa,fm=floors(z,w,rho); t0=time.time()
    r=[lp_k(z,w,k,rho) for k in(20,60,200)]; rm=lp_k(z,w,200,rho,mono=True)
    OUT[nm]=dict(floor_all=fa,floor_mono=fm,lp20=r[0],lp60=r[1],lp200=r[2],lp200mono=rm); print(f'{nm:22s}| {fa:.4f} {fm:.4f} | '+' '.join(f'{x:.4f}' for x in r)+f' | {rm:.4f}  [{time.time()-t0:.0f}s]',flush=True)

# (A) rigorous discrete bound: a_0>=0, B_x(a_{j+1}) >= a_j + rho x, with B_x the Neyman-Pearson power curve of h vs h shifted by x
def np_curve(z,w,x):
    dz=z[1]-z[0]; s=int(round(x/dz)); W=np.concatenate([w,np.zeros(s)]); W1=np.concatenate([np.zeros(s),w])  # law of Z and of Z+x
    lr=np.where(W>0,W1/np.maximum(W,1e-300),np.inf); o=np.argsort(-lr,kind='stable')
    return np.concatenate([[0],np.cumsum(W[o])*dz]),np.concatenate([[0],np.cumsum(W1[o])*dz])
def disc(z,w,x,L,rho):
    A,B=np_curve(z,w,x); a=0
    for _ in range(int(round(L/x))):
        tgt=a+rho*x; i=np.searchsorted(B,tgt); 
        if i>=len(B): return np.nan
        a=0. if B[0]>=tgt else (A[i-1]+(A[i]-A[i-1])*(tgt-B[i-1])/max(B[i]-B[i-1],1e-300))
        i0=np.searchsorted(A,0,side='right')-1   # free power at size zero (support edge)
        if B[i0]>=tgt: a=0.
    return a
print('family | discrete bound vs LP (k=200) at report step .01 and .005 | LP k=1000 step .01 | floor')
viol=[]
for nm in fam:
    z,w=dens(nm); b1,b2=disc(z,w,.01,.3,rho),disc(z,w,.005,.3,rho)
    l1=OUT[nm]['lp200']; l2=lp_k(z,w,200,rho,n=61); l3=lp_k(z,w,1000,rho,n=31)
    OUT[nm].update(disc01=b1,disc005=b2,lp200_fine=l2,lp1000=l3)
    viol+= [l1<b1-1e-6,l2<b2-1e-6,l3<b1-1e-6]
    print(f"{nm:20s}| {b1:.4f}<={l1:.4f}  {b2:.4f}<={l2:.4f} | {l3:.4f} | {OUT[nm]['floor_all']:.4f}",flush=True)
print('any violation of the lower bound:',any(viol))
# (B) explicit finite-k contract: slash iff jittered audited accuracy < tau(r), tau' = rho/f_r(tau)
def ode_contract(z,w,k,rho,p0=.35,p1=.65,n=1201):
    dz=z[1]-z[0]; P=np.linspace(p0,p1,n); F=np.array([binpmf(k,p-z)@(w*dz) for p in P]); dens_=F*k     # density of (Bin/k + U), U~Unif(-1/2k,1/2k), constant on cells
    cum=np.concatenate([np.zeros((n,1)),np.cumsum(F,1)],1)
    pr=w*dz; H=np.concatenate([[0],np.cumsum(pr)]); 
    up=np.where(w>=rho)[0].max(); t=z[up]                         # t*: last point with h>=rho
    edges=(np.arange(k+2)-.5)/k; tau=p0-t; T=[tau]; d=P[1]-P[0]; sub=20
    for i in range(n-1):
        for s in range(sub):
            lam=(s+.5)/sub; c=int(np.clip(np.floor((tau+.5/k)*k),0,k)); f=(1-lam)*dens_[i,c]+lam*dens_[i+1,c]; tau+=d/sub*rho/f
        T.append(tau)
    T=np.array(T)
    def cdf(i,ta): c=np.clip(np.floor((ta+.5/k)*k).astype(int),0,k); return cum[i,c]+F[i,c]*(ta-edges[c])*k
    S=np.array([cdf(i,T) for i in range(n)])                       # S[p,r]=slash prob of type p reporting r
    V=rho*P[None,:]-S; gain=(V-np.diag(V)[:,None]).max(); a=np.diag(S); far=np.abs(P[None,:]-P[:,None])
    return gain,a.max(),a.min(),P-T
print('\nexplicit contract: k | largest gain from any misreport (stake units) | honest slash max | theory floor(monotone)')
for nm in ['gaussian','logistic','gumbel (right skew)','gumbel (left skew)','student t3','bimodal','laplace']:
    z,w=dens(nm)
    for k in (20,60,200,1000):
        g,a,a0,tt=ode_contract(z,w,k,rho); OUT[nm][f'ode{k}']=(g,a); print(f"{nm:20s} k={k:5d} gain {g:.2e} slash {a0:.4f}..{a:.4f} floor {OUT[nm]['floor_mono']:.4f} excess*k {(a-OUT[nm]['floor_mono'])*k:.3f}")


# Small deposits: checking the largest bluff alone must agree with a full search over bluffs, in random cases
from calibration_floor.theory import best_bluff_gain, is_truthful, threshold
rng = np.random.default_rng(0); wrong = cases = 0; e = .10; ge = e*6**.5/np.pi
shapes = [stats.norm(0, e), stats.laplace(0, e/2**.5), stats.logistic(0, e*3**.5/np.pi), stats.gumbel_r(-.5772*ge, ge), stats.gumbel_l(.5772*ge, ge)]
for _ in range(1000):
    H = shapes[rng.integers(5)]; room = rng.uniform(.03, .6); r = 1/np.exp(rng.uniform(np.log(.3), np.log(4))); t = threshold(H, r)
    if np.isnan(t) or abs((H.cdf(t) - H.cdf(t - room))/r - room) < 1e-6: continue
    cases += 1; wrong += is_truthful(H, r, room) != (best_bluff_gain(H, t, r, room) <= 1e-9)
print(f"\nsmall deposits: {cases} random cases, {wrong} disagreements")
