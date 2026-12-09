"""Apply offline recovery gating to a seeded geometry. Never infer a corner from a picture boundary."""
from audit_pose import observe
import cv2 as cv
import numpy as np

def classify(im,q,key):
    z=observe(im,q,key)
    if z is None:return ('hold',0,0.)
    sides,clip,color,step=z
    valid=sum(s['offset_px'] is not None and abs(s['offset_px'])<max(3.5,3.4*step) and s['hits']>=9 for s in sides)
    area=cv.contourArea(np.float32(q))
    h,w=im.shape[:2]
    overlap,poly=cv.intersectConvexConvex(np.float32(q),np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]]))
    ratio=max(0,min(1,float(overlap)/max(area,1)))
    if ratio>=.91 and not clip and valid>=3:return 'full',valid,ratio
    if clip and ratio>=.24 and valid>=2:return 'partial',valid,ratio
    return 'weak',valid,ratio

def recover(frames,baseline,pose,states,key):
    """Examine several frames around a gap, without retiming or replacing reliable old decisions elsewhere."""
    q=np.float32(pose).copy(); base=np.float32(baseline); s=list(states)
    old_ui=np.array([not a.lower().startswith(('no-screen','matte only','pass-through')) for a in s])
    cls=[classify(f,b,key) for f,b in zip(frames,base)]
    old_gaps=np.flatnonzero(~old_ui)
    evidence=np.array([a[0] in ('full','partial') for a in cls])
    result=[]
    for i in range(len(frames)):
        kind,edges,ratio=cls[i]
        if not old_ui[i]:continue # existing no-UI / matte rendering stays unchanged
        close=old_gaps.size and np.min(abs(old_gaps-i))<=7
        if not close:continue
        if kind=='partial':
            # Only observed sides may nudge a pose. Existing virtual geometry is preserved.
            q[i]=base[i]
        if not evidence[i]:
            s[i]='matte only / motion or insufficient physical edges'
            q[i]=base[i]
            result.append(dict(frame=i,action='suppress_sharp_ui',edges=edges,visible_fraction=round(ratio,3)))
        elif i>0 and not old_ui[i-1] and (i+1>=len(frames) or not old_ui[i+1] or not evidence[i+1]):
            s[i]='matte only / isolated recovery'
            q[i]=base[i]
            result.append(dict(frame=i,action='reject_one_frame_relock',edges=edges,visible_fraction=round(ratio,3)))
    active=np.array([not a.lower().startswith(('no-screen','matte only','pass-through')) for a in s])
    restarts=[int(i) for i in np.flatnonzero(active & ~np.r_[False,active[:-1]]) if i>0]
    return q,s,dict(changes=result,restart_frames=restarts,
          before_ui_frames=int(old_ui.sum()),after_ui_frames=int(active.sum()),
          classification=cls)

def matte_streak(frame, coarse):
    """Remove connected green spill on a blur-only frame, without drawing a screen or editing warm skin."""
    q=np.float32(coarse)
    if not cv.isContourConvex(q) or cv.contourArea(q,oriented=True)<500:return frame
    gate=np.zeros(frame.shape[:2],np.uint8)
    cv.fillConvexPoly(gate,np.rint(q).astype(np.int32),1)
    gate=cv.dilate(gate,cv.getStructuringElement(cv.MORPH_ELLIPSE,(25,25)))
    src=frame.astype(np.float32);b,g,r=cv.split(src)
    score=g-np.maximum(r,b)
    strong=(score>62)&(gate>0)
    loose=(score>18)&(r-b<23)
    mask=(loose&(gate>0)).astype('uint8')
    n,labels,stats,_=cv.connectedComponentsWithStats(mask)
    used=set(int(x) for x in np.unique(labels[strong]) if x>0 and stats[x,4]>80)
    if not used:return frame
    connected=np.isin(labels,list(used))
    x=np.clip((score-17)/44.,0,1)
    alpha=x*x*(3-2*x)*connected*(1-np.clip((r-b-9)/22,0,1))
    alpha=cv.GaussianBlur(alpha.astype(np.float32),(0,0),.55)*connected
    # Preserve the recorded luminance gradient in the blur rather than creating a solid dark rectangle.
    sat=np.maximum(r,b)
    lum=.114*b+.587*g+.299*r
    dark=np.clip(.59*sat+.13*lum,16,54)
    neutral=np.stack((dark+3,dark+1,dark-3),axis=-1)
    return np.clip(src*(1-alpha[:,:,None])+neutral*alpha[:,:,None],0,255).astype(np.uint8)
