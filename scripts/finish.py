"""Independent phone foreground finishing. Geometry is an input and is never modified."""
import cv2 as cv
import numpy as np
import phone_track as pt

def smooth(a,b,x):
    t=np.clip((x-a)/max(b-a,1e-5),0,1)
    return t*t*(3-2*t)

def key_signal(im,key):
    b,g,r=cv.split(im.astype('float32'))
    return (g-np.maximum(b,r)) if key=='green' else (b-.55*g-.45*r)

def mean(im,m,sd):
    v=cv.GaussianBlur(m.astype('float32'),(0,0),sd)
    f=cv.GaussianBlur(im*m[...,None],(0,0),sd)
    return f/np.maximum(v[...,None],1e-5),v

# Luma-preserving compensation adds ww/(1-ww) of the removed key to each other channel: 1.42 for green, which
# turns green-lit finger edges magenta (real shot old05). Capped; COMP_MAX is the calibration knob.
COMP_MAX=.85

def finish(frame,ui,q,key,actions):
    h,w=frame.shape[:2]
    if not cv.isContourConvex(q) or cv.contourArea(q,oriented=True)<20:return frame,{}
    lo=np.maximum(q.min(0).astype(int)-20,0)
    hi=np.minimum(q.max(0).astype(int)+21,[w,h])
    x,y=lo;X,Y=hi
    if X-x<4 or Y-y<4:return frame,{}
    img=frame[y:Y,x:X].astype('float32')
    b,g,r=cv.split(img);s=key_signal(img,key)
    qi=(q-lo).astype('float32')
    cutoff=np.zeros(img.shape[:2],np.uint8)
    # A deliberately small edge extension. It cannot reach around a phone bezel to an adjacent colored prop.
    mid=qi.mean(0)
    pad=np.maximum(np.linalg.norm(qi-mid,axis=1,keepdims=True),1)
    edge=qi+(qi-mid)*1.7/pad
    cv.fillConvexPoly(cutoff,np.rint(edge*16).astype('int32'),255,lineType=cv.LINE_AA,shift=4)
    region=cutoff.astype('float32')/255
    inr=region>.65
    peak=float(np.percentile(s[inr],82)) if inr.sum()>35 else 0.
    if peak<24:return frame,dict(no_reliable_key=True)
    high=max(23.,min(100.,peak*.47)); low=max(8.,min(27.,peak*.115))
    # Only process the main plate key that substantially overlaps the geometric center.
    bright=(s>high)&inr
    c,l,stats,ctr=cv.connectedComponentsWithStats(bright.astype('uint8'))
    if c<=1:return frame,dict(no_reliable_key=True)
    j=1+int(np.argmax(stats[1:,4]))
    core=l==j
    if core.sum()<.15*inr.sum():return frame,dict(no_reliable_key=True)
    near=cv.dilate(core.astype('uint8'),cv.getStructuringElement(cv.MORPH_ELLIPSE,(11,11)))>0
    aa=smooth(low,high,s)*near*region
    # Choose clean, opaque skin samples near the mixed edge; never treat the black bezel as skin.
    if key=='green':
        flesh=((r-b>15)&(r-g>10)&(r>46))
    else:
        flesh=((r-g>8)&(r>35)&(s<max(17.,peak*.31)))
    warm=flesh&(s<low)&(region>.45)&near
    fg,fw=mean(img,warm,2.2)
    bg,bw=mean(img,core,2.2)
    mixed=(fw>.025)&(bw>.025)&(region>.45)&near
    fg_w=smooth(.025,.16,fw)*smooth(.025,.16,bw)*mixed
    n_edge=0;n_hand=0
    if 'edge-aa' in actions and mixed.any():
        # Fit the amount of screen color in each mixed pixel using same-frame near-edge samples.
        v=bg-fg
        mix=np.clip(np.sum((img-fg)*v,axis=2)/np.maximum(np.sum(v*v,axis=2),40),0,1)
        mix=cv.GaussianBlur(mix,(0,0),.45)
        weak=(s>low*.5)&(s<high*1.3)&~warm&~core
        weight=fg_w*weak
        aa=aa*(1-weight)+mix*weight*region
        n_edge=int((weight>.20).sum())
    if 'screen-spill' in actions:
        # Fill an incomplete key only within the existing screen silhouette, never on opaque foreground.
        interior=cv.erode((region>.9).astype('uint8'),cv.getStructuringElement(cv.MORPH_ELLIPSE,(7,7)))>0
        aa=np.maximum(aa,smooth(low*.70,high*.75,s)*near*interior*(1-fw.clip(0,1)))
    src=img.copy()
    hand=('hand-'+key in actions or 'hand-auto' in actions)
    if hand and mixed.any():
        # Use nearby reference skin-channel relationship to avoid removing deliberate ambient lighting.
        col=1 if key=='green' else 0
        aa_other=[n for n in range(3) if n!=col]
        reference_chroma=fg[:,:,col]-np.mean(fg[:,:,aa_other],axis=2)
        src_chroma=img[:,:,col]-np.mean(img[:,:,aa_other],axis=2)
        delta=np.clip(src_chroma-reference_chroma-3.,0,55)*fg_w*(1-aa)*near
        ww=(.114,.587,.299)[col]
        src[:,:,col]-=delta
        src[:,:,aa_other]+=delta[...,None]*min(ww/(1-ww),COMP_MAX)
        n_hand=int((delta>2).sum())
    # Warp the unchanged quad at 2x and area downsample; only alpha/foreground pixels changed.
    p0=np.float32([[0,0],[ui.shape[1]-1,0],[ui.shape[1]-1,ui.shape[0]-1],[0,ui.shape[0]-1]])
    M=cv.getPerspectiveTransform(p0,(qi*2+.5).astype('float32'))
    tex=cv.warpPerspective(ui,M,(2*(X-x),2*(Y-y)),flags=cv.INTER_CUBIC,borderMode=cv.BORDER_REPLICATE)
    tex=cv.resize(tex,(X-x,Y-y),interpolation=cv.INTER_AREA).astype('float32')
    lum=cv.cvtColor(img,cv.COLOR_BGR2GRAY)
    clean=aa>.92
    if clean.any():tex*=np.clip(lum/max(8.,float(np.median(lum[clean]))),.76,1.10)[...,None]
    out=frame.copy()
    out[y:Y,x:X]=np.clip(src*(1-aa[...,None])+tex*aa[...,None],0,255).astype('uint8')
    return out,dict(hand_pixels=n_hand,edge_pixels=n_edge,key_pixels=int(clean.sum()))
