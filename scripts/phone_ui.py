"""Phone screen replacement and symptom-guided previews. See --help."""
import argparse, json, shutil, subprocess,sys
from pathlib import Path
from route import ACTIONS,plan

def write(p,data):
    p.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def track_states(d):
    return d.get('status',d.get('statuses',d.get('mode')))

def draws(s):
    a=s.lower().replace('_','-').strip()
    return not a.startswith(('no-screen','matte only','matte-only','hold','pass-through','manual-review','no ui'))

def encode(plate,dest,frames,w,h,fps):
    cmd=['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s',f'{w}x{h}','-r',str(fps),'-i','-','-i',str(plate),'-map','0:v','-map','1:a?','-c:v','libx264','-preset','fast','-threads','2','-pix_fmt','yuv420p','-crf','17','-c:a','aac','-b:a','192k','-movflags','+faststart',str(dest)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as p:
        try:
            for f in frames:p.stdin.write(f.tobytes())
            p.stdin.close()
            if p.wait()!=0:raise RuntimeError('FFmpeg render failed')
        except BaseException:
            p.kill()
            dest.unlink(missing_ok=True)
            raise

def dispatch(a,route,out):
    acts=set(route['actions'])
    if route.get('lock_geometry') and 'isolate-screen' in acts:
        return dict(status='MANUAL_REVIEW',reason='Screen isolation may refit geometry; explicit pose lock prevents this. Use a verified aperture for a matte-only pass.')
    preview=a.preview_geometry and not route.get('lock_geometry') and bool(acts&{'geometry','relock'})
    if acts=={'manual-review'}:
        return dict(status='MANUAL_REVIEW',reason='Unclear symptoms, no render. Inspect original and result at a specific time.')
    if 'manual-review' in acts:
        return dict(status='MANUAL_REVIEW',reason='Manual review was explicitly requested. No render.')
    if not a.plate:return dict(status='INPUT_NEEDED',reason='Supply the original, uncomposited video --plate.')
    if not a.plate.is_file():raise ValueError('Original video not found')
    if a.key is None:return dict(status='INPUT_NEEDED',reason='Select the observed screen color: --key green or --key blue.')
    import cv2 as cv,numpy as np
    cv.setNumThreads(2)
    if acts=={'compose'}:
        if not a.ui or not a.ui.is_file():return dict(status='INPUT_NEEDED',reason='Provide the static UI --ui image.')
        if not (a.quad or a.track):
            return dict(status='INPUT_NEEDED',reason='Supply --quad on a clear --reference frame, or --track. No global-largest guessing.')
        if a.track:
            # The generic v20 renderer has no state support, so use the state-aware path below.
            acts={'render-baseline'}
        else:
            if not shutil.which('ffmpeg'):raise ValueError('FFmpeg not found on PATH')
            cmd=[sys.executable,str(Path(__file__).with_name('compose_phone.py')),str(a.plate),str(a.ui),str(out/'candidate.mp4'),'--key',a.key,'--reference',str(a.reference)]
            if a.quad:cmd+=['--quad',str(a.quad)]
            if a.track:cmd+=['--locked-track',str(a.track)]
            subprocess.run(cmd,check=True)
            rep=read(out/'candidate.track.json')
            lost=sorted(set(rep.get('unreliable_frames',[])+[a.reference+i for i in rep.get('forward',{}).get('unreliable_frames',[])]+[a.reference-i for i in rep.get('backward',{}).get('unreliable_frames',[])]))
            res=dict(status='CANDIDATE',renderer='v20',file='candidate.mp4',locked=bool(a.track),visual_review_required=True,review_frames=lost,warnings=[])
            if lost:res['warnings'].append(f'Tracker lost the screen on {len(lost)} frames; check those first. scripts/auto.py re-seeds per visible segment and reports leaks.')
            return res
    if not a.track:return dict(status='INPUT_NEEDED',reason='Use a matched baseline --track (generate with compose and a clean reference).')
    d=read(a.track)
    q=np.asarray(d.get('screen_quads',[]),dtype=np.float32)
    if q.ndim!=3 or q.shape[1:]!=(4,2) or not np.isfinite(q).all():raise ValueError('Expected finite v20-style screen_quads N × 4 × 2')
    s=track_states(d); has_states=s is not None
    if s is None:s=['tracked']*len(q)
    if not isinstance(s,list) or len(s)!=len(q) or not all(isinstance(x,str) for x in s):raise ValueError('Need one optional status string per frame')
    v=cv.VideoCapture(str(a.plate));fps=v.get(cv.CAP_PROP_FPS)
    w=int(v.get(cv.CAP_PROP_FRAME_WIDTH));h=int(v.get(cv.CAP_PROP_FRAME_HEIGHT))
    length=int(v.get(cv.CAP_PROP_FRAME_COUNT))
    if not v.isOpened() or fps<=0 or length!=len(q) or (d.get('fps') is not None and abs(float(d['fps'])-fps)>.02) or (d.get('size') and d['size']!=[w,h]):
        raise ValueError('Original and baseline need matching working size, frame rate and length')
    for k,z in enumerate(q):
        if draws(s[k]) and (not cv.isContourConvex(z) or cv.contourArea(z,oriented=True)<30):
            raise ValueError(f'Non-convex, too small, or misordered visible quad at frame {k}')
    F=[]
    for i in range(length):
        ok,f=v.read()
        if not ok:raise ValueError(f'Decode failed at frame {i}')
        F.append(f)
    v.release()
    from audit_pose import audit,observe
    from rimlock import refine
    from relock import recover,matte_streak
    from finish import finish
    result=dict(status='CANDIDATE',fps=fps,size=[w,h],frames=len(F),visual_review_required=True,outputs=[],warnings=[])
    new=q.copy();labels=s.copy()
    means={'hand-green','hand-blue','hand-auto','edge-aa','screen-spill'}
    selected=means&acts
    if ('hand-green' in acts and a.key!='green') or ('hand-blue' in acts and a.key!='blue'):
        result['warnings'].append('Spill color inconsistent with the source key: enable only the matching hand route. Other color needs separate review.')
        selected.discard('hand-blue' if a.key=='green' else 'hand-green')
    if acts&{'geometry','relock','audit'}:
        try:
            write(out/'audit.json',audit(a.plate,a.track,a.key));result['outputs'].append('audit.json')
        except (AttributeError,ValueError,TypeError) as e:
            result['warnings'].append('Baseline audit unavailable: '+str(e))
    if 'geometry' in acts:
        enable=np.asarray([draws(x) for x in s])
        enable&=((q[:,:,0]>2)&(q[:,:,0]<w-3)&(q[:,:,1]>2)&(q[:,:,1]<h-3)).all(axis=1)
        new,used,geom=refine(F,q,enable)
        result['geometry']=geom
        if not used.any():result['warnings'].append('No reliable independent rim correction. Keep baseline or use manual anchored corners.')
        # Never give a diagnostic candidate the accepted locked-track field name.
        write(out/'geometry_candidate.json',dict(candidate_quads=new.tolist(),baseline_quads=q.tolist(),status=s,fps=fps,size=[w,h],requires_visual_review=True))
        result['outputs'].append('geometry_candidate.json')
    if 'relock' in acts:
        if not has_states or all(draws(x) for x in s):
            result['warnings'].append('Relock requires marked loss-of-visibility spans. No inferred no-screen intervals.')
        else:
            # v24 tests seeded recovery only; it does not detect screen identity on its own.
            low=['no-screen / hold' if not draws(x) and not x.lower().startswith(('matte only','matte-only')) else x.lower().replace('matte-only','matte only') for x in s]
            new,labels,rec=recover(F,q,new,low,a.key)
            result['relock']=rec
            write(out/'recovery_candidate.json',dict(candidate_quads=new.tolist(),status=labels,fps=fps,size=[w,h],requires_visual_review=True))
            result['outputs'].append('recovery_candidate.json')
    want_isolation='isolate-screen' in acts
    if want_isolation and (a.key!='green' or not all(draws(x) for x in s)):
        result['status']='MANUAL_REVIEW'
        result['warnings'].append('Isolation beta requires a separable bright green screen and no labeled invisible span; split the shot or use a manually drawn aperture.')
        return result
    if preview or selected or want_isolation or 'render-baseline' in acts:
        if not a.ui or not a.ui.is_file():return dict(**(result|dict(status='INPUT_NEEDED',reason='Provide a static UI image --ui to render a preview.')))
        if not shutil.which('ffmpeg'):raise ValueError('FFmpeg not found on PATH')
        ui=cv.imdecode(np.fromfile(a.ui,dtype=np.uint8),cv.IMREAD_COLOR)
        if ui is None:raise ValueError('Cannot read static UI image')
        track_render=new if preview else q
        render_states=labels if preview else s
        n_hand=n_edge=0; review=[]
        if want_isolation:
            from isolate import isolate_sequence
            z=[]
            try:
                for i,(pic,tq,st,diag) in enumerate(isolate_sequence(F,q,ui)):
                    z.append((pic,tq,st,diag))
            except ValueError as e:
                result['status']='MANUAL_REVIEW';result['warnings'].append(str(e));return result
            result['isolated_frames']=sum(x[2] in ('tracked','partial') for x in z)
            write(out/'isolation_candidate.json',dict(candidate_quads=[x[1].tolist() for x in z],status=[x[2] for x in z],fps=fps,size=[w,h],requires_visual_review=True))
            result['outputs'].append('isolation_candidate.json')
            review=[i for i,x in enumerate(z) if x[2].startswith('manual-review')]
            if selected:result['warnings'].append('Isolation preview made alone to protect geometry/matte evidence. Validate isolated track and render separately before combining foreground changes.')
            seq=(x[0] for x in z)
        else:
            def frames():
                nonlocal n_hand,n_edge
                for i,(f,tq,st) in enumerate(zip(F,track_render,render_states)):
                    if not draws(st):
                        if st.lower().startswith(('matte only','matte-only')) and a.key=='green':
                            yield matte_streak(f,tq)
                        else: yield f
                        continue
                    if selected:
                        pic,dg=finish(f,ui,tq,a.key,selected)
                        n_hand+=dg.get('hand_pixels',0);n_edge+=dg.get('edge_pixels',0)
                        if not dg or dg.get('no_reliable_key'):review.append(i)
                        yield pic
                    else:
                        from compose_phone import blend
                        yield blend(f,ui,tq,a.key)
            seq=frames()
        encode(a.plate,out/'candidate.mp4',seq,w,h,fps)
        result['outputs'].append('candidate.mp4')
        result['review_frames']=review
        result['render_pose']='isolated candidate' if want_isolation else 'geometry candidate' if preview else 'baseline unchanged'
        result['hand_pixels_treated_sum']=n_hand
        result['edge_pixels_treated_sum']=n_edge
        if selected&{'hand-green','hand-blue','hand-auto'} and n_hand==0:
            result['warnings'].append('No confident hand spill pixels; do not claim the hand is corrected.')
        if 'edge-aa' in selected and n_edge==0:
            result['warnings'].append('No confident subpixel hand boundary; retain current matte or use manual roto.')
    if not result['outputs']:
        result['status']='MANUAL_REVIEW'
        result['warnings'].append('No verified candidate produced.')
    return result

def cli():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    for mode in ['plan','run']:
        a=sub.add_parser(mode)
        opts=a.add_mutually_exclusive_group(required=True)
        opts.add_argument('--request',help='Describe symptoms in Chinese or English')
        opts.add_argument('--actions',nargs='+',choices=ACTIONS,help='Use explicit skill routing instead of keywords')
        if mode=='run':
            a.add_argument('--plate',type=Path);a.add_argument('--ui',type=Path)
            a.add_argument('--out-dir',type=Path,required=True,help='Must be a new directory')
            a.add_argument('--key',choices=['green','blue'])
            a.add_argument('--track',type=Path)
            a.add_argument('--quad',type=Path)
            a.add_argument('--reference',type=int,default=0)
            a.add_argument('--preview-geometry',action='store_true',help='Render geometry candidate explicitly; not a production approval')
    a=p.parse_args()
    route=dict(actions=list(dict.fromkeys(a.actions)),warnings=[],source='explicit') if a.actions else plan(a.request)
    if a.command=='plan':
        print(json.dumps(route,ensure_ascii=True,indent=2));return 0
    if a.out_dir.exists():p.error('Choose a new output directory')
    a.out_dir.mkdir(parents=True,exist_ok=False)
    write(a.out_dir/'plan.json',route)
    try: result=dispatch(a,route,a.out_dir)
    except (ValueError,RuntimeError,subprocess.CalledProcessError,ImportError,OSError,KeyError) as e:
        result=dict(status='ERROR',reason=str(e))
    write(a.out_dir/'result.json',result)
    print(json.dumps(result,ensure_ascii=True,indent=2))
    return 1 if result['status']=='ERROR' else 2 if result['status'] in ('INPUT_NEEDED','MANUAL_REVIEW') else 0
if __name__=='__main__':sys.exit(cli())
