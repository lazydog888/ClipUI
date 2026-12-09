"""Generic single continuous keyed shot. Python 3.10+, FFmpeg on PATH."""
import argparse, json, os, subprocess
from pathlib import Path
import numpy as np
import cv2 as cv
import phone_track as pt
from plane_lock import plane_lock
from thumb_finish import local_green_finish

def _despill(img,key,where):
    """Cap the key channel at the mean of the other two inside `where` (float32 in, float32 out)."""
    c=1 if key=='green' else 0; o=[x for x in range(3) if x!=c]
    img=img.copy(); img[:,:,c]=np.where(where,np.minimum(img[:,:,c],(img[:,:,o[0]]+img[:,:,o[1]])/2),img[:,:,c])
    return img

def overfill(q,s=1.055):
    """The quad grown by s about the screen's centre in the screen plane. Growing it in the picture instead adds as
    many pixels to the far side as to the near one, so on a tilted phone the UI slid toward the near side (v0.9 review:
    up to 6-10 px of a 600x1300 UI against a 14 px margin on old12, old03, new15; flat-on shots under 2 px)."""
    e=(s-1)/2
    H=cv.getPerspectiveTransform(np.float32([[0,0],[1,0],[1,1],[0,1]]),np.float32(q))
    return cv.perspectiveTransform(np.float32([[[-e,-e],[1+e,-e],[1+e,1+e],[-e,1+e]]]),H)[0]

UNMIX=os.environ.get('PHONE_UI_UNMIX','1')!='0'

def _unmix(region,screen,mask,key,qpoly):
    """Hand edges the way a professional keyer does them (v0.10 review: Blender/Natron kept motion-blurred finger and
    palm edges soft and clean where we left green or white rims, old05, old10, old11, new05). A mixed pixel is
    a*screen colour + (1-a)*hand: take the screen's share out and put the same share of UI in, instead of replacing the
    whole pixel once the key passes a threshold. a comes from G-(R+B)/2, which is linear in the mix, against the local
    clean screen colour. Only in a band around warm foreground (hands): elsewhere glare would turn into a grey veil
    over the UI, the keyers' main fault in the same review. The band follows the quad itself (qpoly, 3 px out), not the
    key-connected mask: a finger's blurred rim (old11 56: key 21, then -1) is outside that mask and kept its olive
    plate colour. A prop beyond the bezel stays out of reach. Returns (band weight, unmixed image) or None."""
    x=region.astype(np.float32); c=1 if key=='green' else 0; o=[i for i in range(3) if i!=c]
    lin=x[...,c]-(x[...,o[0]]+x[...,o[1]])/2
    scr=(mask>.98)&(lin>40)
    if scr.sum()<500: return None
    h,w=lin.shape; sw,sh=max(w//8,2),max(h//8,2)       # local clean screen colour: normalised convolution at 1/8 size
    m=cv.GaussianBlur(cv.resize(scr.astype(np.float32),(sw,sh),interpolation=cv.INTER_AREA),(0,0),3)
    xs=cv.GaussianBlur(cv.resize(x*scr[...,None],(sw,sh),interpolation=cv.INTER_AREA),(0,0),3)
    G=cv.resize(xs/np.maximum(m[...,None],1e-3),(w,h),interpolation=cv.INTER_LINEAR)
    G=np.where(cv.resize(m,(w,h))[...,None]>.02,G,np.median(x[scr],0))
    a=np.clip(lin/np.maximum(G[...,c]-(G[...,o[0]]+G[...,o[1]])/2,20),0,1)
    fg=((a<.15)&(qpoly>0)&(x[...,2]>x[...,0]+5)).astype(np.uint8)   # warm, almost no screen: hands, not the dark bezel
    # (a<.5 to reach new05's green-lit underside was tried: lime turned olive, the holes stayed, the UI jumped less
    # only by chance; the band stays tight)
    if not fg.any(): return None
    band=(cv.dilate(fg,cv.getStructuringElement(cv.MORPH_ELLIPSE,(25,25)))>0)&(qpoly>0)
    unm=np.clip(x-a[...,None]*G,0,255)+screen*a[...,None]
    return cv.GaussianBlur(band.astype(np.float32),(0,0),2)*(qpoly>0),unm

def _pick(lab,ids):
    """np.isin(lab, ids) for small int labels, by lookup table (np.isin sorts every pixel; auto.pick is the same)."""
    lut=np.zeros(int(lab.max())+1,bool); lut[np.asarray(ids,int)]=True; return lut[lab]

def blend(frame,ui,q,key,fg_despill=False,despill_zone=None):
    """despill_zone (full-frame bool): despill the plate there before the UI is mixed in, so the UI keeps its colours."""
    h,w=frame.shape[:2]
    c=q.mean(0)
    # Slight geometric overfill, but chroma limits coverage to the glass.
    over=overfill(q)
    screen,area=pt.warp_ui(ui,over,(w,h))
    region=frame[area]; yy,xx=area
    src=region.astype(np.float32)
    mask=np.zeros(src.shape[:2],np.uint8)
    cv.fillConvexPoly(mask,np.rint((over-[xx.start,yy.start])*16).astype('int32'),255,lineType=cv.LINE_AA,shift=4)
    mask=mask.astype('float32')/255
    sig=pt.signal(region,key)
    spots=None
    g8=cv.cvtColor(region,cv.COLOR_BGR2GRAY); luminance=g8.astype(np.float32)   # once per call (was converted 3-4 times)
    low,high=(5.,39.) if key=='green' else (13.,43.)
    hi=high
    a=np.clip((sig-low)/(hi-low),0,1)
    a=a*a*(3-2*a)
    # Only key that belongs to this screen: pieces touching the quad's interior (fingers may split the glass into
    # several). A same-colour prop that the overfill ring reaches across the black bezel stays untouched.
    # Connectivity is cut at 40 % of the screen's own key strength: the bezel's blur glow (shot 12: screen 242,
    # bezel 18-40, folder 62-73) must not bridge to a dull prop. 3 px of growth keeps the screen's own blur fringe.
    core=np.zeros(sig.shape,np.uint8)
    cv.fillConvexPoly(core,np.rint(c+(q-c)*.97-[xx.start,yy.start]).astype('int32'),1)
    v=sig[(core>0)&(sig>15)]
    if v.size:
        _,lab=cv.connectedComponents((sig>.4*float(np.median(v))).astype(np.uint8))
        ids=np.unique(lab[(core>0)&(lab>0)])
        # Inside the quad, full-strength key is screen even when glare isolates it (old08 green specks, sig ~60);
        # weaker key there is left to the connectivity rule so green-lit fingers stay opaque.
        speck=cv.dilate(((core>0)&(sig>high)).astype(np.uint8),np.ones((3,3),np.uint8))>0
        scr_all=_pick(lab,ids)
        grow=(cv.dilate(scr_all.astype(np.uint8),np.ones((7,7),np.uint8))>0)|speck
        # Warm glare on a green screen (new22, sunset: the top-left reads B/G/R 5/125/90 against 5/125/28, key ~35,
        # just under the connectivity cut, so it stayed green). A green screen emits almost no blue and warm light adds
        # red: inside the quad, still greener than red, almost no blue, brighter than the screen (glare adds light;
        # new22's corner 101 vs 82), and joined to the screen without crossing anything darker = screen. Skin and dull
        # props carry blue (shot 12's folder, fingers); a green-lit finger is shaded skin, darker than the screen (new05).
        if key=='green':
            inq=np.zeros(sig.shape,np.uint8); cv.fillConvexPoly(inq,np.rint(q-[xx.start,yy.start]).astype('int32'),1)
            B,G,Rr=(region[:,:,i].astype(np.int16) for i in range(3))
            lum=luminance; scr=scr_all&(core>0)
            # ...and only near the screen's border (within 20 % of the short side), where glare spreads in from the
            # rim; a green-lit finger in the middle of the glass has almost no blue either (new05 macro).
            short=min(np.linalg.norm(q[(k+1)%4]-q[k]) for k in range(4))
            band=cv.distanceTransform(inq,cv.DIST_L2,3)<.2*short
            ok=(inq>0)&band&(G>Rr+8)&(B<np.minimum(25,.3*Rr+8))&(lum>1.05*float(np.median(lum[scr])) if scr.any() else False)
            warm=None
            if np.any(ok):                                # most shots have no warm glare: skip the labelling
                _,lc=cv.connectedComponents((ok|scr).astype(np.uint8)); keep=np.unique(lc[scr]); keep=keep[keep>0]
                warm=ok&_pick(lc,keep)&~scr if len(keep) else None
            if warm is not None and warm.any():
                a=np.where(warm,np.maximum(a,np.clip((sig-4)/8,0,1)),a); grow=grow|warm
        # Pale reflection spots on the glass (new25: car-window light leaves blobs at lum ~170 on a 71 screen, key 11-18,
        # half keyed and left olive): much brighter than the screen, still tinted toward the key colour (skin, white
        # props and new05's shaded green-lit finger are not), small. Screen; their brightness goes back over the UI below.
        kc=1 if key=='green' else 0; oc=[x for x in range(3) if x!=kc]
        lumr=luminance
        n,lh,st,_=cv.connectedComponentsWithStats(((a<.5)&(core>0)).astype(np.uint8))
        cnt=np.maximum(st[:,4].astype(np.float64),1); fl=lh.ravel()
        ml=np.bincount(fl,lumr.ravel(),n)/cnt; mc=[np.bincount(fl,region[...,ch].ravel().astype(np.float64),n)/cnt for ch in range(3)]
        sl=float(np.median(lumr[(core>0)&(sig>high)])) if ((core>0)&(sig>high)).any() else 1e9
        good=(st[:,4]>=12)&(st[:,4]<=.02*cv.contourArea(np.float32(q)))&(ml>1.5*sl)&(mc[kc]>np.maximum(mc[oc[0]],mc[oc[1]])+5)
        good[0]=False; spots=good[lh]
        if spots.any(): spots=(cv.dilate(spots.astype(np.uint8),np.ones((7,7),np.uint8))>0)&(core>0)   # + the half-keyed rim
        if spots.any(): a=np.where(spots,1.,a); grow=grow|spots
        a=a*grow
        # Small holes in the key closed all round by screen: markers or specks under a pale reflection (v0.12 review,
        # b2_08 / b3_08: a ring marker at sig 4 inside a sky reflection stayed as a grey ring, '+' marks as teal ones).
        # Hands come in from outside the screen, so they are never enclosed; a dark camera hole stays as it is.
        inq2=np.zeros(sig.shape,np.uint8); cv.fillConvexPoly(inq2,np.rint(q-[xx.start,yy.start]).astype('int32'),1)
        inq2=cv.erode(inq2,np.ones((5,5),np.uint8))
        nh,lh,sh,_=cv.connectedComponentsWithStats(((a<.5)&(inq2>0)).astype(np.uint8))
        if nh>1:
            enc=(sh[:,4]<=.01*cv.contourArea(np.float32(q)))&(np.bincount(lh.ravel(),luminance.ravel(),nh)/np.maximum(sh[:,4],1)>.45*min(sl,255.))
            enc[0]=False; enc[np.unique(lh[(inq2>0)&(cv.erode(inq2,np.ones((3,3),np.uint8))==0)])]=False   # reaches the rim: from outside
            if enc.any(): e=enc[lh]; a=np.where(e,1.,a); grow=grow|e
        mask=mask*grow    # the finger/spill finish below must not touch the prop either
    # For a chromakey bubble around the finger, cut chroma instead of making the finger translucent.
    if key=='green':
        src,a=local_green_finish(src,mask,a)
    if spots is not None and spots.any(): a=np.where(spots,1.,a)   # the finger finish reads warm spots as skin (R>B, G-R<20)
    local=mask*a
    # Despill only the plate layer (fingers, edges): the UI is mixed in afterwards untouched.
    if fg_despill: src=_despill(src,key,mask>0)
    if despill_zone is not None: src=_despill(src,key,despill_zone[area])
    # Slight, limited plate modulation retains contact shade without painting green pixels into the UI.
    strong=local>.9
    if strong.any():
        # Tracking markers (darker key printed on the screen, tools/定位螢幕_*.png) are screen, not shade: left in, every
        # cross and corner mark came out as a grey imprint on the UI (marker test pack 2026-12-08). A marker is small
        # and much darker than the screen around it; a finger's contact shade is broad and soft, so a local median
        # (wider than any solid marker) follows the shade and fills only the marks.
        lum0=max(float(np.median(luminance[strong])),1.)
        if ((sig>25)&(luminance<.8*lum0)&strong).sum()>50:
            k=int(.2*min(np.linalg.norm(q[(i+1)%4]-q[i]) for i in range(4)))|1
            med=cv.medianBlur(g8,max(min(k,255),5)).astype(np.float32)
            mk=cv.dilate(((sig>25)&(luminance<med-25)).astype(np.uint8),np.ones((5,5),np.uint8))>0
            luminance=np.where(mk,med,luminance)
        m=max(float(np.median(luminance[strong])),1.)
        shade=np.clip(luminance/m,.77,1.05)
        screen=np.clip(screen.astype(np.float32)*shade[:,:,None],0,255)
    out=frame.copy() if despill_zone is None else _despill(frame.astype(np.float32),key,despill_zone).astype('uint8')
    res=src*(1-local[:,:,None])+screen*local[:,:,None]
    # Output only: auto.py's grey QA stand-in (a broadcast view) keeps the plain mix, which leaves more key at hand
    # edges, so the checks stay at least as strict; the final recheck sees the real result (v0.11: 37 % slower otherwise).
    if UNMIX and any(ui.strides) and (u:=_unmix(region,screen,mask,key,cv.dilate(cv.fillConvexPoly(
            np.zeros(region.shape[:2],np.uint8),np.rint(q-[xx.start,yy.start]).astype('int32'),1),np.ones((7,7),np.uint8)))) is not None:
        bw,unm=u; res=res*(1-bw[:,:,None])+unm*bw[:,:,None]
    if spots is not None and spots.any():   # the reflection, screened over the UI as in auto.glare_render
        refl=(np.clip((luminance-70)/185,0,1)*.55*cv.GaussianBlur(spots.astype(np.float32),(0,0),1.5))[:,:,None]
        res=255-(255-res)*(1-refl)
    out[area]=np.clip(res,0,255).astype('uint8')
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument('plate',type=Path);p.add_argument('ui',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--key',choices=['green','blue'],default='green')
    p.add_argument('--model',choices=['rigid','similarity'],default='similarity')
    p.add_argument('--reference',type=int,default=0)
    p.add_argument('--quad',type=Path,help='JSON list of four [x,y] in order TL,TR,BR,BL, on reference frame')
    p.add_argument('--locked-track',type=Path,help='Reuse an existing screen_quads track exactly')
    p.add_argument('--radius',type=int,default=16);p.add_argument('--sigma',type=float,default=.9)
    a=p.parse_args()
    cap=cv.VideoCapture(str(a.plate))
    fps=cap.get(cv.CAP_PROP_FPS);frames=[]
    while True:
        ok,f=cap.read()
        if not ok: break
        frames.append(f)
    cap.release()
    if not frames or fps<=0: p.error('Cannot decode input video')
    if not (0<=a.reference<len(frames)):p.error('Reference frame out of range')
    h,w=frames[0].shape[:2]
    ui=cv.imdecode(np.fromfile(a.ui,dtype=np.uint8),cv.IMREAD_COLOR)
    if ui is None: p.error('Cannot read UI image')
    if a.locked_track:
        saved=json.loads(a.locked_track.read_text())
        if saved.get("size")!=[w,h] or abs(float(saved.get("fps",0))-fps)>.001:
            p.error('Tracking resolution / fps do not match input')
        qs=np.asarray(saved["screen_quads"],dtype=np.float32)
        if qs.shape!=(len(frames),4,2): p.error('Tracking length does not match input')
        report={"tracking_reused":True}
        lock_report={"frames":len(frames),"tracking_reused":True}
    else:
        q=np.asarray(json.loads(a.quad.read_text()),np.float32) if a.quad else pt.detect(frames[a.reference],a.key)
        if q.shape!=(4,2) or not cv.isContourConvex(q):p.error('Quad must be convex and ordered TL,TR,BR,BL')
        fw,report,_=pt.track(frames[a.reference:],q,a.key,a.model,a.radius,a.sigma)
        if a.reference:
            bw,back_report,_=pt.track(frames[a.reference::-1],q,a.key,a.model,a.radius,a.sigma)
            report={'forward':report,'backward':back_report}
            qs=np.concatenate([bw[:0:-1],fw])
        else: qs=fw
        qs, lock_report=plane_lock(frames,qs,a.key)
        report["plane_lock"]=lock_report
    a.output.parent.mkdir(exist_ok=True,parents=True)
    cmd=['ffmpeg','-v','error','-y','-filter_threads','2','-f','rawvideo','-pix_fmt','bgr24','-s',f'{w}x{h}','-r',str(fps),'-i','-','-i',str(a.plate),'-map','0:v','-map','1:a?','-c:v','libx264','-threads','3','-crf','16','-pix_fmt','yuv420p','-c:a','aac','-b:a','192k','-movflags','+faststart',str(a.output)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as ff:
        for f,quad in zip(frames,qs):
            ff.stdin.write(blend(f,ui,quad,a.key).tobytes())
        ff.stdin.close()
        if ff.wait()!=0: raise RuntimeError('FFmpeg render failed')
    report.update({'fps':fps,'size':[w,h],'screen_quads':qs.tolist(),'tracking_model':a.model})
    a.output.with_suffix('.track.json').write_text(json.dumps(report,indent=2))
    print({k:v for k,v in lock_report.items() if k!='train_edges'},flush=True)
if __name__=='__main__':main()
