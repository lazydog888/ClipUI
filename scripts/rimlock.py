"""Grayscale screen-rim check/refinement. A track is a geometric seed, never evidence of visibility.
Geometry search uses grayscale profiles only; four-point seed establishes identity and absolute placement."""
import cv2 as cv
import numpy as np
from scipy.ndimage import gaussian_filter1d
cv.setNumThreads(2)
C=np.float32([[28,28],[320,28],[320,540],[28,540]])
W,H=349,569
D=np.roll(C,-1,axis=0)-C
normal=np.stack([-D[:,1],D[:,0]],axis=1)/np.linalg.norm(D,axis=1)[:,None]
ts=np.linspace(.11,.89,37)
xs=np.arange(-17,18,dtype='float32')
grid=np.float32(C[:,None,None,:]+D[:,None,None,:]*ts[None,:,None,None]+normal[:,None,None,:]*xs[None,None,:,None]).reshape(-1,len(xs),2)
FIT=np.arange(len(ts))%4!=1
SEARCH=np.arange(-5,6)

def profile(im,q):
    if not cv.isContourConvex(q) or cv.contourArea(q,oriented=True)<500:
        return np.zeros((4,len(ts),len(xs)-1),dtype='float32'),np.zeros((4,len(ts)),bool)
    h,w=im.shape[:2]
    pos=cv.perspectiveTransform(grid.reshape(-1,1,2),cv.getPerspectiveTransform(C,q)).reshape(grid.shape)
    ok=((pos[:,:,0]>2)&(pos[:,:,0]<w-3)&(pos[:,:,1]>2)&(pos[:,:,1]<h-3)).all(axis=1).reshape(4,len(ts))
    l=cv.cvtColor(im,cv.COLOR_BGR2GRAY)
    a=cv.remap(l,pos[:,:,0],pos[:,:,1],cv.INTER_LINEAR).reshape(4,len(ts),-1).astype('float32')
    a=np.diff(gaussian_filter1d(a,.85,axis=2),axis=2)
    p=a[:,:,9:25]
    # Flat regions or isolated weak gradients should not vote.
    ok&=(np.max(abs(p),axis=2)>4.5)&(np.linalg.norm(p,axis=2)>8)
    return a,ok

def match(A,B):
    src,ma=A; dst,mb=B
    a=src[:,:,9:25]
    scores=[]
    for shift in SEARCH:
        b=dst[:,:,9+shift:25+shift]
        norm=np.linalg.norm(a,axis=2)*np.linalg.norm(b,axis=2)
        scores.append(np.sum(a*b,axis=2)/np.maximum(norm,1)-abs(shift)*.010)
    u=np.stack(scores,axis=-1);k=u.argmax(-1)
    at=np.indices(k.shape);z=u[at[0],at[1],k]
    lo=u[at[0],at[1],np.maximum(0,k-1)]
    hi=u[at[0],at[1],np.minimum(len(SEARCH)-1,k+1)]
    fur=np.max(np.where(abs(np.arange(len(SEARCH))-k[...,None])>=3,u,-1),axis=-1)
    f=np.clip(.5*(lo-hi)/np.minimum(lo-2*z+hi,-.0001),-.5,.5)
    ok=ma&mb&(z>.79)&(z-fur>.065)&(k>0)&(k<len(SEARCH)-1)
    return SEARCH[k]+f,ok

def linefit(a,valid,held):
    x=ts-.5
    m=valid&FIT
    if m.sum()<10 or np.ptp(x[m])<.36:return None
    K=np.stack([np.ones(m.sum()),x[m]],1);y=a[m]
    v=abs(y-np.median(y))<2.3
    if v.sum()<9 or np.ptp(K[v,1])<.35:return None
    coef=np.linalg.solve(K[v].T@K[v]+np.diag([.08,.5]),K[v].T@y[v])
    z=valid&~FIT
    if z.sum()<4:return None
    residual=abs(a[z]-coef[0]-coef[1]*x[z])
    if np.percentile(residual,75)>1.65:return None
    return coef

def refine(frames,Q,enabled):
    Q=np.asarray(Q,dtype='float32')
    profiles=[profile(f,q) for f,q in zip(frames,Q)]
    active=np.flatnonzero(enabled)
    correction=np.full((len(Q),4,2),np.nan,np.float32)
    hold=[]
    refs=[]
    for segment in np.split(active,np.where(np.diff(active)>1)[0]+1):
        if len(segment)<8:continue
        # Quality is only used to pick discrete anchor frames, not to average motion.
        ref=[]
        for bin in np.array_split(segment,min(5,max(1,len(segment)//16))):
            if len(bin):ref.append(max(bin,key=lambda k: profiles[k][1].sum()))
        refs.extend(int(j) for j in ref)
        for j in segment:
            vote=[[] for _ in range(4)]
            raw=[[] for _ in range(4)]
            for k in ref:
                if j==k:continue
                a,ok=match(profiles[k],profiles[j])
                for i in range(4):
                    co=linefit(a[i],ok[i],None)
                    if co is not None:
                        vote[i].append(co)
                        raw[i].append((a[i],ok[i]))
            for i,v in enumerate(vote):
                if len(v)<min(2,max(1,len(ref)-1)):continue
                v=np.asarray(v)
                # Require anchors to agree; changing reflections and occluders may invalidate a side.
                m=np.median(v,axis=0)
                if np.percentile(abs(v[:,0]-m[0]),75)>1.45:continue
                if abs(m[0])>3.7 or abs(m[1])>5.4:continue
                correction[j,i]=m
                hold.extend((j,i,float(a[k]), float(ts[k]-.5)) for a,ok in raw[i] for k in np.flatnonzero(ok&~FIT))
    c=correction.copy()
    # Center each side on the stable anchor track. Only apply relative corrections, not a change of screen inset.
    if len(active):
        for i in range(4):
            v=np.isfinite(c[:,i,0])
            if v.any():c[v,i]-=np.median(c[v,i],axis=0)
    out=Q.copy();applied=np.zeros(len(Q),bool)
    for j in active:
        good=np.isfinite(c[j,:,0])
        if good.sum()<3:continue
        q=C.copy();coeff=np.nan_to_num(c[j])
        for i in range(4):
            k=(i-1)%4
            q[i]+=normal[i]*(coeff[i,0]-.5*coeff[i,1])+normal[k]*(coeff[k,0]+.5*coeff[k,1])
        cand=cv.perspectiveTransform(q[None],cv.getPerspectiveTransform(C,Q[j]))[0]
        if cv.isContourConvex(cand) and np.max(np.linalg.norm(cand-Q[j],axis=1))<7:
            out[j]=cand;applied[j]=True
    return out,applied,dict(reference_frames=refs,frames_with_support=int(np.isfinite(c[:,:,0]).any(1).sum()),
                             frames_refined=int(applied.sum()),max_adjustment_px=float(np.max(np.linalg.norm(out-Q,axis=2))),
                             heldout_probes=len(hold))
