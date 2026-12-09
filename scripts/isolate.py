"""Separate a bright green phone aperture from nearby less-saturated green. Not a general keyer."""
import cv2 as cv
import numpy as np

def get_component(im,prev):
    b,g,r=cv.split(im.astype('int16'));s=g-np.maximum(b,r)
    # Brightness-separated key; baseline is only a region identity hint, not the screen's boundary.
    ref=np.zeros(s.shape,'uint8')
    cv.fillConvexPoly(ref,np.rint(prev).astype('int32'),1)
    area=int(ref.sum())
    k=cv.getStructuringElement(cv.MORPH_ELLIPSE,(5,5))
    # A conservative seed finds the neon island first. Do not estimate the
    # background from a prior region that might itself cut across the phone.
    m=cv.morphologyEx((s>108).astype('uint8'),cv.MORPH_CLOSE,k)
    count,l,stats,cen=cv.connectedComponentsWithStats(m,8)
    if count<2:raise ValueError('no separable neon island')
    h,w=m.shape
    overlaps=np.bincount(l[ref>0],minlength=count);overlaps[0]=0
    j=int(np.argmax(overlaps[1:])+1)
    island=l==j
    if overlaps[j]<max(1500,.62*area) or stats[j,4]<h*w*.025 or stats[j,4]>1.20*area or overlaps[j]/max(1,stats[j,4])<.79:
        raise ValueError('Key island is not well supported by the phone location; use manual aperture')
    outside=(cv.dilate(island.astype('uint8'),np.ones((91,91),'uint8'))>0)&(cv.dilate(island.astype('uint8'),np.ones((15,15),'uint8'))==0)
    x=s[island]; y=s[outside]
    bg=float(np.percentile(y,90)) if y.size>60 else 0.
    if x.size<300 or np.percentile(x,50)<max(135,bg+55):
        raise ValueError('No separable bright green screen; mark manual review')
    c=max(cv.findContours((l==j).astype('uint8'),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_NONE)[0],key=cv.contourArea)
    return (l==j),c[:,0,:].astype('float32'),s

def line_fit(points):
    vec=cv.fitLine(np.float32(points),cv.DIST_HUBER,0,.01,.01).ravel()
    x,y=vec[2:4]; n=np.float32([-vec[1],vec[0]])
    return n,float(n@np.float32([x,y]))

def solve_pair(a,b):
    return np.linalg.solve(np.stack([a[0],b[0]]),[a[1],b[1]])

def fit_boundaries(im,cnt,prior,ratio):
    h,w=im.shape[:2]
    ycut=(cnt[:,1]>h-4).sum()>16
    # The four vertices of a simplified convex hull are an independent coarse fit.
    hull=cv.convexHull(cnt)
    coarse=None
    ref=np.float32(prior)
    for frac in [.007,.010,.013,.017,.022]:
        p=cv.approxPolyDP(hull,cv.arcLength(hull,True)*frac,True)[:,0,:]
        if len(p)==4:
            if cv.contourArea(p,oriented=True)<0:p=p[::-1]
            p=min([np.roll(p,j,axis=0) for j in range(4)],key=lambda x:np.linalg.norm(x-ref))
            if cv.contourArea(p)>h*w*.03:coarse=p;break
    if coarse is None:coarse=ref
    e=np.roll(coarse,-1,axis=0)-coarse
    sides=[];held=[]
    for i in range(4):
        a=coarse[i];v=e[i];length=np.linalg.norm(v)
        t=(cnt-a)@v/(length*length)
        dist=(cnt-a)@np.float32([-v[1],v[0]])/length
        ids=np.flatnonzero((t>.13)&(t<.87)&(abs(dist)<max(9,length*.045))&(cnt[:,1]<h-4)&(cnt[:,0]>2)&(cnt[:,0]<w-3))
        # Spread the samples by arc position. Withhold every fifth contour sample.
        if (i==2 and ycut) or len(ids)<55:
            sides.append(None);held.append(None)
        else:
            ln=line_fit(cnt[ids[np.arange(len(ids))%5!=2]])
            sides.append(ln)
            held.append(float(np.percentile(abs(cnt[ids[np.arange(len(ids))%5==2]]@ln[0]-ln[1]),90)))
    if any(sides[i] is None for i in [0,1,3]): return coarse,held,ycut
    q=coarse.copy()
    q[0]=solve_pair(sides[3],sides[0]);q[1]=solve_pair(sides[0],sides[1])
    if sides[2] is not None:
        q[2]=solve_pair(sides[1],sides[2]);q[3]=solve_pair(sides[2],sides[3])
    else:
        # Bottom is off-camera: retain full screen height from the nearest fully visible pose.
        ht=np.linalg.norm(q[1]-q[0])*ratio
        for j,i,origin in [(2,1,q[1]),(3,3,q[0])]:
            v=np.float32([sides[i][0][1],-sides[i][0][0]])
            if v[1]<0:v=-v
            q[j]=origin+ht*v
    if not cv.isContourConvex(q) or cv.contourArea(q,oriented=True)<h*w*.026:return coarse,held,ycut
    return q,held,ycut

def matte(im,mask,s,stencil=None):
    # Only the selected phone island may be replaced. Never darken same-color items across the bezel.
    mask=mask.astype('uint8')
    ker=cv.getStructuringElement(cv.MORPH_ELLIPSE,(7,7))
    shell=cv.dilate(mask,ker)>0
    erode=cv.erode(mask,cv.getStructuringElement(cv.MORPH_ELLIPSE,(5,5)))>0
    x=np.clip((s.astype('float32')-39.)/112.,0,1)
    alpha=x*x*(3-2*x)*shell
    alpha[erode]=1.
    if stencil is not None:
        b,g,r=cv.split(im.astype('float32'))
        # In the predicted glass interior only, restore reflection-covered green that no longer
        # meets the chroma threshold; don't interpolate a hole across warm opaque fingers.
        inside=(stencil>.12)&((s>27)|(g>130))&(r-b<35)&(g>70)
        added=stencil*inside
        alpha=np.maximum(alpha,added)
        shell|=inside
    return alpha,shell

def draw(im,ui,q,alpha,shell):
    h,w=im.shape[:2];uw,uh=ui.shape[1],ui.shape[0]
    coord=np.float32([[0,0],[uw-1,0],[uw-1,uh-1],[0,uh-1]])
    q=np.float32(q); cen=q.mean(0);qi=cen+(q-cen)*1.026 # extend underneath the rounded island, which is the true matte
    x,y=np.maximum(np.floor(q.min(0)-20).astype(int),[0,0]);X,Y=np.minimum(np.ceil(q.max(0)+20).astype(int),[w,h])
    # The projected graphic is antialiased separately from the rounded source matte.
    M=cv.getPerspectiveTransform(coord,(2*(qi-[x,y])+.5).astype('float32'))
    screen=cv.warpPerspective(ui,M,(2*(X-x),2*(Y-y)),flags=cv.INTER_CUBIC,borderMode=cv.BORDER_REPLICATE)
    screen=cv.resize(screen,(X-x,Y-y),interpolation=cv.INTER_AREA).astype('float32')
    crop=im[y:Y,x:X].astype('float32')
    a=alpha[y:Y,x:X]
    light=cv.cvtColor(crop,cv.COLOR_BGR2GRAY)
    if np.count_nonzero(a>.95):
        norm=np.median(light[a>.95]);shade=np.clip(light/max(norm,1.),.74,1.12)
        screen*=shade[:,:,None]
    # Suppress only spill in the one- to three-pixel screen boundary. Preserve the black bezel/background.
    B,G,R=cv.split(crop)
    reduce=np.clip((G-np.maximum(B,R)-28)*.63,0,67)*shell[y:Y,x:X]*(1-a)
    crop[:,:,1]=G-reduce
    # Soft reflected light is carried in the plate. Remove the artificial green hue,
    # while allowing pale reflected light inside the screen to brighten the UI a little.
    spec=np.clip((np.minimum(B,R)-60.)/108.,0,1)*np.clip((150.-(G-np.maximum(B,R)))/100.,0,1)
    screen=screen*(1-.28*spec[:,:,None])+np.array([179.,177.,172.],np.float32)*(.28*spec[:,:,None])
    out=im.copy()
    out[y:Y,x:X]=np.clip(crop*(1-a[:,:,None])+screen*a[:,:,None],0,255).astype('uint8')
    return out

def isolate_sequence(F,BQ,ui):
    h,w=F[0].shape[:2];masks=[];cnt=[];sigs=[]
    errors=[]
    for f,b in zip(F,BQ):
        # One unusable frame (e.g. phone half out of frame) marks only that frame for review.
        try: m,c,s=get_component(f,b)
        except ValueError as e: m=c=s=None; errors.append(str(e))
        masks.append(m);cnt.append(c);sigs.append(s)
    if len(errors)==len(F): raise ValueError(errors[0])
    unusable=lambda C,b:(np.float32(b),[None]*4,False)
    fit=lambda f,C,b,r:fit_boundaries(f,C,b,r) if C is not None else unusable(C,b)
    raw=[fit(f,C,b,2.3) for f,C,b in zip(F,cnt,BQ)]
    pres=[i for i,(q,x,c) in enumerate(raw) if not c and all(a is not None and a<5 for a in x)]
    if len(pres)<4:raise ValueError('Need at least four clean full-screen shapes for isolation')
    q_ref=np.float32([raw[i][0] for i in pres[:8]])
    r=np.linalg.norm(q_ref[:,3]-q_ref[:,0],axis=1)/np.linalg.norm(q_ref[:,1]-q_ref[:,0],axis=1)
    rat=float(np.median(r)); h,w=F[0].shape[:2]
    pose=[fit(f,C,b,rat) for f,C,b in zip(F,cnt,BQ)]
    borrowed=[]
    valid=[i for i,(q,z,cut) in enumerate(pose) if not cut and all(v is not None and v<4 for v in z)]
    for i,(q,z,cut) in enumerate(pose):
        if cut or masks[i] is None or all(v is not None and v<4 for v in z):continue
        before=[k for k in valid if 0<i-k<=5]
        after=[k for k in valid if 0<k-i<=5]
        if not before or not after:continue
        lo=max(before);hi=min(after);q0=pose[lo][0];q1=pose[hi][0]
        if np.max(np.linalg.norm(q0-q1,axis=1))>34:continue
        u=(i-lo)/(hi-lo); anchor=q0*(1-u)+q1*u
        # Refit from the bracketed pose so any available visible edges still inform the result.
        q2,ev,_=fit_boundaries(F[i],cnt[i],anchor,rat)
        use=q2 if all(v is not None and v<4 for v in ev) and np.max(np.linalg.norm(q2-anchor,axis=1))<14 else anchor
        # Reject interpolation if it doesn't actually overlap the isolated source screen.
        extra=np.zeros((h,w),'uint8');cv.fillConvexPoly(extra,np.rint(use).astype('int32'),1)
        j=np.count_nonzero(extra&masks[i])/max(1,np.count_nonzero(extra|masks[i]))
        if j>.90:
            pose[i]=(use,ev,False)
            borrowed.append(i)
    unit=np.float32([[0,0],[319,0],[319,639],[0,639]])
    # Learn the rounded screen aperture from clean real frames, not a rectangular quad.
    pool=valid[::max(1,len(valid)//20)]
    learned=None
    if len(pool)>=4:
        bank=[cv.warpPerspective(masks[i].astype('float32'),cv.getPerspectiveTransform(pose[i][0],unit),(320,640)) for i in pool]
        learned=np.median(bank,axis=0).astype('float32')

    records=[]
    for i,(f,b,m,s,(q,held,cut)) in enumerate(zip(F,BQ,masks,sigs,pose)):
        if i not in borrowed and not cut and (any(z is None or z>5 for z in held)):
            yield f,b,'manual-review / ambiguous isolated perimeter',dict(held=held)
            continue
        stencil=cv.warpPerspective(learned,cv.getPerspectiveTransform(unit,q),(w,h)) if learned is not None else None
        a,sh=matte(f,m,s,stencil)
        out=draw(f,ui,q,a,sh)
        assert np.array_equal(f[~sh],out[~sh])
        yield out,q,'partial' if cut else 'tracked',dict(held=held,assisted=i in borrowed,local_coverage=int(sh.sum()))
