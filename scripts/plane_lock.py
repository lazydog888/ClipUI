"""Frame-local projective screen lock, with fit and independent temporal check."""
import numpy as np
import cv2 as cv
from scipy.optimize import least_squares
import phone_track as support
import json

TS=np.linspace(.085,.915,57,dtype=np.float32)
TOP=np.float32([[0,0],[1,0],[1,1],[0,1]])
UV=(TOP[:,None,:]+(np.roll(TOP,-1,axis=0)-TOP)[:,None,:]*TS[None,:,None]).reshape(-1,2)
SIDE=np.repeat(np.arange(4),len(TS))
HELD=(np.arange(len(UV))%5==2)
RAD=22
OFF=np.arange(-RAD,RAD+1,dtype='float32')

def transform(q, uv=UV):
    return cv.perspectiveTransform(np.asarray(uv,np.float32)[None],cv.getPerspectiveTransform(TOP,np.asarray(q,np.float32)))[0]

def observe(signal, q, key, lum=None):
    nn=np.roll(q,-1,axis=0)-q
    nn=np.column_stack((-nn[:,1],nn[:,0]));nn/=np.linalg.norm(nn,axis=1)[:,None]
    nn=nn[SIDE]
    centers=transform(q)
    grids=(centers[:,None]+nn[:,None]*OFF[None,:,None]).astype('float32')
    rows=cv.remap(signal,grids[:,:,0],grids[:,:,1],cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
    # Screen is on the inside, so a thumb entering from this side does not by itself count as an edge.
    # Use both near and far support: a red/skin-colored strip inside the screen fails the test.
    inside=(rows[:,5:-1]+rows[:,6:])/2
    outside=(rows[:,:-6]+rows[:,1:-5])/2
    delta=inside-outside
    lo,step=(28,11) if key=='green' else (21,7)
    ok=(inside>lo)&(delta>step)&(outside<inside*.74)
    if lum is not None:
        # The outside of a real screen edge is the black bezel. A finger over the glass is green-to-skin too, but the
        # skin is brighter than the bezel: without this check a finger near an edge pulls the quad and the UI scales
        # with it (new07: 7 % of the accepted edge points, on every frame, were finger edges).
        lrows=cv.remap(lum,grids[:,:,0],grids[:,:,1],cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
        ok&=(lrows[:,:-6]+lrows[:,1:-5])/2<.8*(lrows[:,5:-1]+lrows[:,6:])/2
    idx=np.arange(len(rows))
    local=(rows[:,4:-2]-rows[:,2:-4])
    score=np.where(ok,delta+.4*local-.44*np.abs(OFF[3:-3]),-1e3)
    k0=score.argmax(1); k=k0+3
    a,b,c=(score[idx,np.clip(k0+i,0,score.shape[1]-1)] for i in [-1,0,1])
    dv=np.where((a>0)&(c>0),np.clip(.5*(a-c)/np.minimum(a-2*b+c,-.001),-.5,.5),0.)
    shift=OFF[k]+dv
    good=(b>0)&(np.abs(shift)<=RAD-4)
    return centers+nn*shift[:,None],nn,good

def plane_lock(frames, seeds, key, wide=False):
    val=[];v18=[]; qout=[];checks=[]; ncoverage=[]
    for frame,seed in zip(frames,seeds):
        q0=np.asarray(seed,np.float32)
        signal=support.signal(frame,key)
        obs,nn,good=observe(signal,q0,key,cv.cvtColor(frame,cv.COLOR_BGR2GRAY).astype(np.float32))
        train=np.flatnonzero(good&~HELD); q=q0.copy()
        counts=np.bincount(SIDE[train],minlength=4)
        # High degrees of freedom fit only when all four edges are supported.
        # Partial occlusions use a softly constrained solution around the safe seed.
        gain=np.repeat(np.clip(counts/15.,.12,1.),2)
        gain=np.minimum(gain,np.roll(gain,2))
        reg=(.23+.84*(1-gain)).astype(np.float64)
        if len(train)>=23 and (counts>=6).sum()>=2:
            def r(x):
                # Explicit double-precision perspective solve: avoid float32 numerical Jacobian zero steps.
                a,b,c,d = np.asarray(q0,dtype=np.float64)+x.reshape(4,2)
                da=b-c; db=d-c; dc=a-b+c-d
                g,h=np.linalg.solve(np.stack([da,db],axis=1),dc)
                u,v=UV[train].T;u=u[:,None];v=v[:,None]
                est=(a+(b-a+g*b)*u+(d-a+h*d)*v)/(1+g*u+h*v)
                residual=np.sum((est-obs[train])*nn[train],axis=1)
                return np.r_[residual,reg*x]
            try:
                limit=20. if wide and (counts>=12).sum()==4 else 13.
                fit=least_squares(r,np.zeros(8),bounds=(-limit,limit),loss='soft_l1',f_scale=1.15,max_nfev=17)
                q=q0+fit.x.reshape(4,2)
                if not cv.isContourConvex(q.astype('float32')): q=q0.copy()
            except (ValueError,np.linalg.LinAlgError): pass
        test=good&HELD
        old=np.sum((transform(q0)-obs)*nn,axis=1)
        new=np.sum((transform(q)-obs)*nn,axis=1)
        v18.append(np.where(test,old,np.nan));val.append(np.where(test,new,np.nan))
        ncoverage.append(counts.tolist());qout.append(q.astype('float32'))
        checks.append([obs[test],test])
    def metrics(a):
        a=np.asarray(a)
        v=a[np.isfinite(a)]
        dd=np.diff(a,axis=0); dd=dd[np.isfinite(dd)]
        if not len(v): return dict(median_px=None,p90_px=None,motion_residual_p90_px=None,samples=0)
        return dict(median_px=round(float(np.median(abs(v))),3),p90_px=round(float(np.percentile(abs(v),90)),3),motion_residual_p90_px=round(float(np.percentile(abs(dd),90)),3) if len(dd) else None,samples=len(v))
    report={'v18_seed':metrics(v18),'projective':metrics(val),'frames':len(qout),'train_edges':ncoverage}
    return np.asarray(qout),report
