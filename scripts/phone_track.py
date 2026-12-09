"""Screen-space tracking: chroma-to-bezel boundary, robust pose, held-out checks."""
import cv2 as cv
import numpy as np
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter1d

# (no thread cap: auto.py runs one shot at a time and should use every core)

def signal(f, key):
    b,g,r=cv.split(f.astype(np.float32))
    return g-np.maximum(r,b) if key=='green' else b-r

def detect(f,key):
    s=signal(f,key); mask=(s>(48 if key=='green' else 40)).astype('uint8')
    cs,_=cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
    if not cs: raise ValueError('No screen detected: choose a clean reference with --quad')
    c=max(cs,key=cv.contourArea)
    box=cv.boxPoints(cv.minAreaRect(c))
    box=box[np.argsort(np.arctan2(*(box-box.mean(0))[:,::-1].T))]
    a=np.argmin(box.sum(1))
    return np.roll(box,-a,axis=0).astype('float32')

def track(frames,q,key='green',model='similarity',radius=16,sigma=0.9,refine=True):
    q=np.array(q,np.float32)
    center=q.mean(0)
    t=np.linspace(.10,.90,38,dtype=np.float32)
    d=np.roll(q,-1,axis=0)-q
    pts=(q[:,None,:]+d[:,None,:]*t[None,:,None]).reshape(-1,2)
    normals=np.repeat(np.stack([-d[:,1],d[:,0]],axis=1)/np.linalg.norm(d,axis=1)[:,None],len(t),axis=0)
    relative=pts-center
    keep=np.arange(len(pts))%4!=1
    offsets=np.arange(-radius,radius+1,dtype=np.float32)
    threshold=26 if key=='green' else 20
    npar={'rigid':3,'similarity':4}[model]
    def rot(p):
        s,c=np.sin(p[2]),np.cos(p[2]); return np.array([[c,-s],[s,c]])
    def apply(p,coords):
        factor=np.exp(p[3]) if npar==4 else 1.
        return (coords-center)@rot(p).T*factor+center+p[:2]
    def observe(f,p):
        pp=apply(p,pts)
        nn=normals@rot(p).T
        grids=(pp[:,None]+nn[:,None]*offsets[None,:,None]).astype('float32')
        chroma=cv.remap(signal(f,key),grids[:,:,0],grids[:,:,1],cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
        lum=cv.remap(cv.cvtColor(f,cv.COLOR_BGR2GRAY).astype('float32'),grids[:,:,0],grids[:,:,1],cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
        edge=(chroma[:,3:-1]+chroma[:,4:])/2-(chroma[:,1:-3]+chroma[:,:-4])/2
        # The bezel-side of the transition must be darker than the screen side.
        dark=(lum[:,3:-1]+lum[:,4:])/2-(lum[:,1:-3]+lum[:,:-4])/2
        valid=(chroma[:,4:]>threshold)&(chroma[:,:-4]<threshold*.84)&(dark>0)
        score=np.where(valid,edge+.22*dark-.28*np.abs(offsets[2:-2]),-1e3)
        j=score.argmax(axis=1)
        ii=np.arange(len(pts)); k=j+2
        h0=score[ii,np.maximum(j-1,0)]
        h1=score[ii,j]
        h2=score[ii,np.minimum(j+1,score.shape[1]-1)]
        delta=np.clip(.5*(h0-h2)/np.minimum(h0-2*h1+h2,-.001),-.5,.5)
        delta[(h0<0)|(h2<0)]=0
        shifts=offsets[k]+delta
        good=(h1>(9 if key=='green' else 6)) & (np.abs(shifts)<radius-2)
        return pp+nn*shifts[:,None],nn,good
    p=np.zeros(npar)
    base=np.zeros(len(pts))
    o,n,g=observe(frames[0],p)
    # Baseline geometry may deliberately sit inside/outside the key edge. Learn
    # fixed per-sample offsets, so those differences are not animated as drift.
    if refine:
        for j in range(4):
            sl=slice(j*len(t),(j+1)*len(t))
            vals=np.sum((o[sl]-pts[sl])*n[sl],axis=1)
            gg=g[sl]
            base[sl]=np.interp(t,t[gg],vals[gg]) if gg.sum()>=5 else 0.
    def predict(p, ids):
        factor=np.exp(p[3]) if npar==4 else 1.
        return apply(p,pts[ids])+base[ids,None]*(normals[ids]@rot(p).T)*factor
    poses=[]; conf=[]; checks=[]
    for f in frames:
        obs,nn,ok=observe(f,p)
        ids=np.where(ok&keep)[0]; test=np.where(ok&~keep)[0]
        enough=len(ids)>=24 and len(np.unique(ids//len(t)))>=3
        if enough:
            prev=p.copy()
            def res(x):
                reg=np.array([(x[3]-prev[3])*24]) if npar==4 else np.empty(0)
                return np.r_[np.sum((predict(x,ids)-obs[ids])*nn[ids],axis=1),reg]
            lim=np.array([radius*.65,radius*.65,.04]+([.045] if npar==4 else []))
            sol=least_squares(res,p,bounds=(p-lim,p+lim),loss='soft_l1',f_scale=1.35,max_nfev=18)
            err=np.abs(res(sol.x)[:len(ids)])
            enough=float(np.median(err))<3.2
            if enough: p=sol.x
        poses.append(p.copy());conf.append(bool(enough))
        checks.append((obs[test],nn[test],test))
    poses=np.asarray(poses); valid=np.flatnonzero(conf); ix=np.arange(len(poses))
    if not len(valid): raise ValueError('Tracking failed: choose a cleaner reference or tighten the screen seed')
    for j in range(npar):
        poses[:,j]=np.interp(ix,valid,poses[valid,j])
    smooth=gaussian_filter1d(poses,sigma,axis=0,mode='nearest') if sigma>0 else poses
    quads=np.array([apply(p,q) for p in smooth],dtype=np.float32)
    def stats(candidate=None):
        err=[]
        for i,(o,n,ids) in enumerate(checks):
            if not (conf[i] and len(ids)): continue
            if candidate is None: est=predict(smooth[i],ids)
            elif candidate[i] is None: continue
            else:
                h=cv.getPerspectiveTransform(q,np.asarray(candidate[i],dtype=np.float32))
                est=cv.perspectiveTransform((pts[ids]+base[ids,None]*normals[ids]).astype('float32')[None],h)[0]
            err.extend(np.abs(np.sum((est-o)*n,axis=1)).tolist())
        return {'heldout_edge_median_px':round(float(np.median(err)),3),'heldout_edge_p90_px':round(float(np.percentile(err,90)),3),'samples':len(err)} if err else {}
    return quads, {'new':stats(),'confident_frames':len(valid),'frames':len(frames),'unreliable_frames':np.flatnonzero(~np.asarray(conf)).tolist()},stats

def warp_ui(ui,q,size,softness=.42):
    """Band-limit in output pixels. Render at 2x, integrate with area resize."""
    w,h=size; uh,uw=ui.shape[:2]
    q=np.asarray(q,np.float32)
    lo=np.maximum(np.floor(q.min(0)-5).astype(int),0)
    hi=np.minimum(np.ceil(q.max(0)+6).astype(int),[w,h])
    x,y=lo; rw,rh=(hi-lo)
    if min(rw,rh)<=0: raise ValueError('Screen quad is outside the frame')
    if not any(ui.strides):   # np.broadcast_to of one colour (auto.py's grey QA stand-in): the warp is that colour
        return np.full((rh,rw,3),ui.flat[0],np.uint8),(slice(y,y+rh),slice(x,x+rw))
    # Far-away phone: the UI shrinks far below the 2x canvas and a single warp aliases (jagged edges, grid moire;
    # new13 pulled back). Pre-shrink it with area averaging to the size it will cover on the 2x canvas.
    tw=2*max(np.linalg.norm(q[1]-q[0]),np.linalg.norm(q[2]-q[3])); th=2*max(np.linalg.norm(q[3]-q[0]),np.linalg.norm(q[2]-q[1]))
    if uw>1.5*tw or uh>1.5*th:
        ui=cv.resize(ui,(max(int(round(min(uw,1.25*tw))),8),max(int(round(min(uh,1.25*th))),8)),interpolation=cv.INTER_AREA); uh,uw=ui.shape[:2]
    k=cv.getPerspectiveTransform(np.float32([[0,0],[uw-1,0],[uw-1,uh-1],[0,uh-1]]),((q-lo)*2+.5).astype('float32'))
    pre=cv.warpPerspective(ui,k,(2*rw,2*rh),flags=cv.INTER_CUBIC,borderMode=cv.BORDER_REPLICATE)   # 2x cubic → blur → area resize
    if softness>0: pre=cv.GaussianBlur(pre,(0,0),2*softness)
    return cv.resize(pre,(rw,rh),interpolation=cv.INTER_AREA),(slice(y,y+rh),slice(x,x+rw))
