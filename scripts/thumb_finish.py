"""Local foreground finishing only; never changes screen pose or exposure."""
import cv2 as cv
import numpy as np

def smoothstep(a,b,x):
    t=np.clip((x-a)/(b-a),0,1)
    return t*t*(3-2*t)

def blue_thumb_finish(bgr, screen_alpha, quad):
    x=bgr.copy()
    # Canonical band where the left hand actually crosses the glass on Shot 05.
    xy=np.float32([[0,0],[1,0],[1,1],[0,1]])
    hmat=cv.getPerspectiveTransform(xy,quad.astype('float32'))
    uv=np.float32([[-.11,.36],[.55,.36],[.55,.91],[-.11,.91]])
    polygon=cv.perspectiveTransform(uv[None],hmat)[0]
    H,W=x.shape[:2]
    left,top=np.maximum(np.floor(polygon.min(0)-12).astype(int),[0,0])
    right,bot=np.minimum(np.ceil(polygon.max(0)+12).astype(int),[W,H])
    area=(slice(top,bot),slice(left,right))
    patch=x[area]
    box=np.zeros(patch.shape[:2],np.uint8)
    cv.fillConvexPoly(box,np.rint(polygon-[left,top]).astype('int32'),255)
    aa=screen_alpha[area]
    around=cv.dilate((aa>.5).astype('uint8'),cv.getStructuringElement(cv.MORPH_ELLIPSE,(45,45))).astype('float32')
    b,g,r=cv.split(patch)
    y=.114*b+.587*g+.299*r
    # Remove only the excess magenta (green deficit) in cool-lit skin. Neutral/cyan fill remains.
    want=.76*r+.24*b
    deficit=np.maximum(want-g-2.2,0)
    confidence=smoothstep(18,29,r)*smoothstep(3,13,b-r)*smoothstep(12,24,y)
    w=cv.GaussianBlur(box.astype('float32')/255*around*(1-aa)*confidence,(0,0),1.35)
    delta=np.minimum(deficit,23.)*w*.88
    # Preserve 601 luma and skin detail; small chroma changes affect no texture/opacity.
    green_inc=.52*delta
    other=.587/(.114+.299)*green_inc
    x[area]=np.stack((b-other,g+green_inc,r-other),-1)
    return x

def local_green_finish(src, mask, base_alpha):
    """Recover subpixel hand coverage from the original mixed green/skin pixels."""
    b,g,r=cv.split(src)
    green=g-np.maximum(r,b)
    legacy_a=base_alpha*np.where(r>b+8,np.clip((g-r-20)/23,0,1),1)
    legacy_rgb=src.copy()
    legacy_rgb[:,:,1]-=np.minimum(np.maximum(g-np.maximum(r,b),0),26)*mask*(1-legacy_a)
    # Old key is preserved outside a narrow band where the warm foreground meets the screen.
    fg=((r-b>15)&(green<5)&(mask>.60)).astype('uint8')
    bg=((green>48)&(mask>.82)).astype('uint8')
    ker=cv.getStructuringElement(cv.MORPH_ELLIPSE,(15,15))
    nearfg=cv.dilate(fg,ker).astype(np.float32)
    nearbg=cv.dilate(bg,ker).astype(np.float32)
    change=nearfg*nearbg*(mask>.70)
    if not change.any():
        return legacy_rgb,legacy_a
    # Everything below only changes pixels where `change` is set (elsewhere usable=0 leaves the legacy result), and
    # its blurs reach at most 9+2 px: work on the band's bounding box plus 16 px instead of the whole screen.
    x0,y0,bw,bh=cv.boundingRect(change.astype(np.uint8))
    H,W=change.shape; box=(slice(max(y0-16,0),min(y0+bh+16,H)),slice(max(x0-16,0),min(x0+bw+16,W)))
    rgb_b,a_b=_band(src[box],g[box],r[box],b[box],green[box],fg[box],bg[box],change[box],legacy_rgb[box],legacy_a[box])
    out_rgb=legacy_rgb.copy(); out_rgb[box]=rgb_b
    out_a=legacy_a.copy(); out_a[box]=a_b
    return out_rgb,out_a

def _band(src,g,r,b,green,fg,bg,change,legacy_rgb,legacy_a):
    def local_mean(m):
        w=cv.GaussianBlur(m.astype('float32'),(0,0),2.25)
        val=cv.GaussianBlur(src*m[:,:,None],(0,0),2.25)
        return val/np.maximum(w[:,:,None],1e-5),w
    F,wf=local_mean(fg)
    B,wb=local_mean(bg)
    # Linear chroma interpolation is less sensitive to the plate's local shadow than RGB luminance.
    def c(im):
        cB,cG,cR=cv.split(im)
        return np.stack([cG-cR,(cR-cB)*.58],axis=-1)
    d=c(B)-c(F)
    alpha=np.clip(np.sum((c(src)-c(F))*d,axis=-1)/np.maximum(np.sum(d*d,axis=-1),45),0,1)
    usable=change*smoothstep(.025,.14,wf)*smoothstep(.025,.14,wb)
    # Restrict smoothing to the mixed-pixel band; freeze definite skin and definite screen.
    alpha=cv.GaussianBlur(alpha,(0,0),.48)
    alpha=np.where((fg>0)&(green<0),0,alpha)
    alpha=np.where((bg>0)&(green>56),1,alpha)
    a_new=legacy_a*(1-usable)+alpha*usable
    # Recover foreground color at the mixed edge using a bounded, same-side skin color extension.
    frac=np.clip(a_new/(1-a_new+.22),0,1)
    green_res=np.maximum(g-(.60*r+.40*b)-4.,0)
    clean=src.copy()
    clean[:,:,1]=g-green_res*np.clip(usable*(.53+.47*frac),0,1)
    amount=usable*smoothstep(.06,.72,a_new)*.80
    clean=(1-amount[:,:,None])*clean+amount[:,:,None]*F
    return legacy_rgb*(1-usable[:,:,None])+clean*usable[:,:,None],a_new
