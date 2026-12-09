"""Review existing screen tracking against uncomposited green/blue screen pixels.
Read-only audit: ambiguous evidence never changes the track or authorizes rendering.
"""
import argparse, json
from pathlib import Path
from collections import Counter
import cv2 as cv
import numpy as np

NAMES = ["top","right","bottom","left"]
T = np.linspace(.13,.87,29,dtype=np.float32)
R = np.arange(-18,19,dtype=np.float32)
cv.setNumThreads(2)

def observe(im,q,key):
    h,w=im.shape[:2]
    q=np.asarray(q,dtype=np.float32)
    if q.shape!=(4,2) or not np.isfinite(q).all() or not cv.isContourConvex(q) or cv.contourArea(q,oriented=True)<=0:
        return None
    e=np.roll(q,-1,axis=0)-q
    length=np.linalg.norm(e,axis=1)
    if np.min(length)<12:return None
    normals=np.stack([-e[:,1],e[:,0]],axis=1)/length[:,None]
    p=q[:,None,:]+e[:,None,:]*T[None,:,None]
    # Keep the probe diameter proportional to screen scale, but bounded in source pixels.
    step=float(np.clip(min(length)/210,.55,1.4))
    grid=(p[:,:,None,:]+normals[:,None,None,:]*R[None,None,:,None]*step).reshape(-1,len(R),2)
    z=cv.remap(im,grid[:,:,0],grid[:,:,1],cv.INTER_LINEAR).reshape(4,len(T),len(R),3).astype(np.float32)
    vis=((grid[:,:,0]>=2)&(grid[:,:,0]<=w-3)&(grid[:,:,1]>=2)&(grid[:,:,1]<=h-3)).all(1).reshape(4,len(T))
    B,G,C=np.moveaxis(z,3,0)
    pick=key
    if pick=='auto':
        # Infer color from the local probes, not the entire image.
        central=vis[...,None]
        g=(G-np.maximum(B,C))[...,24:33]
        b=(B-np.maximum(G,C))[...,24:33]
        pick='green' if np.sum((g>22)&central)>=np.sum((b>22)&central) else 'blue'
    sig=G-np.maximum(B,C) if pick=='green' else B-np.maximum(G,C)
    delta=(sig[...,4:]+sig[...,3:-1]-sig[...,1:-3]-sig[...,:-4])*.5
    peaks=np.argmax(delta,axis=2)
    ids=np.indices(peaks.shape)
    strong=delta[ids[0],ids[1],peaks]
    prev=delta[ids[0],ids[1],np.maximum(0,peaks-1)]
    nex=delta[ids[0],ids[1],np.minimum(delta.shape[-1]-1,peaks+1)]
    frac=np.clip(.5*(prev-nex)/np.minimum(prev-2*strong+nex,-.01),-.5,.5)
    at=(R[peaks+2]+frac)*step
    outside=np.median(sig[...,:6],axis=2)
    inside=np.median(sig[...,-6:],axis=2)
    good=vis&(inside>22)&(inside-outside>20)&(strong>14)&(peaks>0)&(peaks<delta.shape[-1]-1)
    sides=[]
    for i,n in enumerate(NAMES):
        x=at[i,good[i]]; t=T[good[i]]
        fit=None; mad=None
        if len(x)>=7 and np.ptp(t)>=.27:
            m=np.median(x)
            inliers=np.abs(x-m)<=max(2.,2.8*step)
            if inliers.sum()>=7 and inliers.mean()>=.55 and np.ptp(t[inliers])>=.24:
                fit=round(float(np.median(x[inliers])),3)
                mad=round(float(np.median(abs(x[inliers]-fit))),3)
        sides.append(dict(side=n,on_canvas=int(vis[i].sum()),hits=int(good[i].sum()),offset_px=fit,mad_px=mad))
    clipped=bool(np.any((q[:,0]<0)|(q[:,1]<0)|(q[:,0]>=w)|(q[:,1]>=h)))
    return sides,clipped,pick,step

def route(o,prior):
    if prior in {'NO SCREEN','HOLD','MATTE ONLY','MANUAL REVIEW'} or prior.startswith(('NO SCREEN ','PASS THROUGH','MATTE ONLY ','NO UI','TURNED','OFFSCREEN')):
        return 'KEEP_NO_UI'
    if o is None:return 'REVIEW_GEOMETRY'
    sides,clipped,pick,step=o
    z=[s['offset_px'] for s in sides if s['offset_px'] is not None]
    if len(z)<(2 if clipped else 3):return 'REVIEW_PARTIAL' if clipped else 'REVIEW_LOW_EVIDENCE'
    if sum(abs(x)>max(2.6,3*step) for x in z)>=2 or max(abs(x) for x in z)>max(5.,5.5*step):
        return 'REVIEW_OFFSET'
    return 'PARTIAL_EVIDENCE' if clipped else 'ALIGNED_EDGE_EVIDENCE'

def audit(video,track,key,start_frame=0,inject=None):
    src=json.loads(Path(track).read_text())
    seq=src.get('frames') if isinstance(src.get('frames'),list) else None
    quads=[x.get('corners') for x in seq] if seq is not None else src.get('screen_quads')
    if not isinstance(quads,list) or not quads: raise ValueError('Missing a nonempty screen_quads or frames list')
    st=[x.get('status',x.get('state','')) for x in seq] if seq is not None else src.get('status',src.get('statuses',src.get('mode',['']*len(quads))))
    if not isinstance(st,list) or len(st)!=len(quads):raise ValueError('Track state length does not match corners')
    v=cv.VideoCapture(str(video))
    fps=v.get(cv.CAP_PROP_FPS)
    if src.get('fps') and abs(float(src['fps'])-fps)>.04: raise ValueError('Track and video frame rates differ')
    total=int(v.get(cv.CAP_PROP_FRAME_COUNT))
    if not v.isOpened() or fps<=0 or start_frame<0 or start_frame+len(quads)>total:raise ValueError('Video/track time range mismatch')
    if start_frame:v.set(cv.CAP_PROP_POS_FRAMES,start_frame)
    f=[];inject_counts=Counter()
    for i,q in enumerate(quads):
      ok,im=v.read()
      if not ok:raise ValueError(f'Failed to decode frame {start_frame+i}')
      ww,hh=im.shape[1],im.shape[0]
      size=src.get('size')
      if size and list(size)!=[ww,hh]:raise ValueError(f'Track resolution {size} does not match video {(ww,hh)}')
      prior=str(st[i]).upper().replace('_',' ').replace('-',' ').strip()
      o=observe(im,q,key) if q is not None and 'NO SCREEN' not in prior and 'MATTE ONLY' not in prior else None
      label=route(o,prior)
      f.append(dict(frame=start_frame+i,state=label,prior=st[i],sides=o[0] if o else [],sampled_key=o[2] if o else None))
      if inject and label=='ALIGNED_EDGE_EVIDENCE':
        for x in inject:
          moved=observe(im,np.asarray(q)+[x,0],key)
          inject_counts[(x,route(moved,prior))]+=1
    v.release()
    counts=Counter(a['state'] for a in f)
    spans=[]
    for a in f:
       state=a['state']; i=a['frame']
       if spans and spans[-1]['state']==state: spans[-1]['last']=i
       else: spans.append(dict(first=i,last=i,state=state))
    # Report edge motion only when both adjacent frames support the same side.
    motion={}
    for k,side in enumerate(NAMES):
       z=[x['sides'][k]['offset_px'] if x['sides'] else None for x in f]
       dz=[abs(b-a) for a,b in zip(z,z[1:]) if a is not None and b is not None]
       motion[side]={'adjacent_pairs':len(dz),'offset_change_p90_px':round(float(np.percentile(dz,90)),3) if dz else None}
    shifted={str(x):{k:n for (shift,k),n in inject_counts.items() if shift==x} for x in (inject or [])}
    return dict(fps=fps,video_frame_count=total,audited_frames=len(f),counts=counts,side_motion=motion,spans=spans,frames=f,artificial_shift_on_original_aligned_frames=shifted)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('video');p.add_argument('track');p.add_argument('-o','--output',required=True);p.add_argument('--key',default='auto',choices=['green','blue','auto']);p.add_argument('--start-frame',type=int,default=0);p.add_argument('--inject',type=float,nargs='*')
    a=p.parse_args();r=audit(a.video,a.track,a.key,a.start_frame,a.inject)
    Path(a.output).write_text(json.dumps(r,ensure_ascii=False,indent=1),encoding='utf-8')
    print(json.dumps({'audited':r['audited_frames'],'counts':r['counts'],'shift':r['artificial_shift_on_original_aligned_frames']}))
if __name__=='__main__':main()
