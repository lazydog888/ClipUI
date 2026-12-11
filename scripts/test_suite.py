"""Self-contained route and pixel smoke tests, no project assets required."""
import unittest, tempfile, subprocess, sys, json
from pathlib import Path
import numpy as np, cv2 as cv
from route import plan
from finish import finish
from isolate import get_component

class Routing(unittest.TestCase):
    def test_symptom_routes(self):
        expectations={
          'UI抖動':{'geometry'},'漏綠光':{'screen-spill'},
          '綠色文件夾被吃掉，背景干擾':{'isolate-screen'},
          '手指綠光/藍光，還有鋸齒':{'hand-green','hand-blue','edge-aa'},
          '拇指泛藍和鋸齒，UI 不抖':{'hand-blue','edge-aa'},
          '手指變紫、同色背景被吃掉':{'hand-auto','isolate-screen'},
          '翻面後重新入畫':{'relock'},'請幫我合成手機螢幕':{'compose'},
          '看起來怪':{'manual-review'},'不要重跑追蹤，但UI有抖動':{'audit'},
          'finger blue spill, jagged matte':{'hand-blue','edge-aa'},
          # A negation between subject and symptom cancels it.
          'UI 沒有抖，但手指邊緣有鋸齒':{'edge-aa'},'UI沒有飄':{'manual-review'},
          '背景沒有被吃掉，只是手指泛綠':{'hand-green'},'tracking unstable':{'geometry'},
          '綠幕沒去乾淨':{'screen-spill'},'手機邊框露出一圈綠邊':{'screen-spill'},
          '螢幕上的字在晃':{'geometry'},'幫我把這段換成新的螢幕畫面':{'compose'},
        }
        for text,v in expectations.items():
            with self.subTest(text=text): self.assertEqual(set(plan(text)['actions']),v)

    def test_manual_exit_writes_no_video(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'out'
            e=subprocess.run([sys.executable,str(Path(__file__).with_name('phone_ui.py')),'run','--request','怪怪的','--out-dir',str(p)],capture_output=True)
            self.assertEqual(e.returncode,2)
            self.assertEqual(json.loads((p/'result.json').read_text())['status'],'MANUAL_REVIEW')
            self.assertFalse((p/'candidate.mp4').exists())

def example(key):
    f=np.full((320,240,3), (38,41,45),dtype='uint8')
    q=np.float32([[48,33],[187,33],[187,291],[48,291]])
    plate=np.float32([37,211,48] if key=='green' else [207,63,43])
    skin=np.float32([63,100,156] if key=='green' else [92,94,138])
    cv.fillConvexPoly(f,q.astype('int32'),plate.tolist())
    # A hand-like synthetic foreground with controlled subpixel border.
    y,x=np.mgrid[:320,:240]; z=np.sqrt(((x-168)/1.35)**2+(y-180)**2)
    valid=(z<35)&(x>=48)&(x<=187)&(y>=33)&(y<=291)
    a=np.clip((35.-z)/4.,0,1)
    f[valid]=(skin*a[valid,None]+plate*(1-a[valid,None])).astype('uint8')
    return f,q,z

class Pixels(unittest.TestCase):
    def test_locked_finger_routes_both_colors(self):
        ui=np.full((320,170,3),(105,106,107),'uint8')
        for key in ['green','blue']:
            with self.subTest(key=key):
                f,q,_=example(key)
                q_copy=q.copy()
                out,result=finish(f,ui,q,key,{'hand-'+key,'edge-aa'})
                self.assertTrue(np.array_equal(q_copy,q))
                self.assertGreater(result['hand_pixels'],0)
                self.assertGreater(result['edge_pixels'],0)
                self.assertTrue(np.array_equal(out[0:20],f[0:20]))
                self.assertTrue(np.array_equal(out[177:184,163:172],f[177:184,163:172]))
    def test_isolation_stops_connected_same_green(self):
        f,q,_=example('green')
        cv.rectangle(f,(0,0),(238,56),(36,216,42),-1)
        with self.assertRaises(ValueError):get_component(f,q)

class Auto(unittest.TestCase):
    def test_seed_quad_and_border(self):
        from auto import screen_quad,runs
        f,q,_=example('green')
        got=screen_quad(f,'green')
        self.assertIsNotNone(got)
        self.assertLess(np.abs(got[0]-q).max(),3)
        cut=f.copy();cut[250:,48:188]=(37,211,48)   # screen continues past the bottom edge
        self.assertIsNone(screen_quad(cut,'green'))
        self.assertEqual(runs([1,2,3,6,20,21]),[(1,6),(20,21)])

def phone(screen=(37,211,48), prop=False):
    """Grey room, black bezel, keyed screen; prop=True puts a dull green folder right behind the bezel (shot old12)."""
    f=np.full((320,240,3),(150,150,150),'uint8')
    if prop: f[:, 180:]=(70,140,60)
    q=np.float32([[60,40],[180,40],[180,280],[60,280]])
    cv.rectangle(f,(52,32),(188,288),(25,25,25),-1)
    cv.fillConvexPoly(f,q.astype('int32'),screen)
    return f,q

class V04(unittest.TestCase):
    def test_grey_standin_skips_warp(self):
        import phone_track as pt
        ui=np.random.default_rng(0).integers(0,255,(200,100,3),np.uint8)
        q=np.float32([[10,12],[90,15],[88,170],[12,166]])
        a,ra=pt.warp_ui(np.broadcast_to(np.uint8(128),ui.shape),q,(120,200))
        b,rb=pt.warp_ui(np.full_like(ui,128),q,(120,200))
        self.assertEqual(ra,rb); self.assertTrue(np.array_equal(a,b))
    def test_despill_keeps_ui_colours(self):
        from compose_phone import blend
        f,q=phone(); ui=np.full((400,200,3),(40,200,40),'uint8')   # a green UI
        zone=np.ones(f.shape[:2],bool)
        plain=blend(f,ui,q,'green'); spilled=blend(f,ui,q,'green',despill_zone=zone)
        c=(slice(100,220),slice(90,150))
        self.assertLess(np.abs(plain[c].astype(int)-spilled[c]).max(),2)   # UI untouched
        self.assertGreater(int(spilled[c][...,1].mean()),150)
    def test_prop_behind_bezel_untouched(self):
        from compose_phone import blend
        f,q=phone(prop=True); ui=np.full((400,200,3),128,'uint8')
        out=blend(f,ui,q,'green')
        self.assertTrue(np.array_equal(out[:,195:],f[:,195:]))          # folder keeps its colour
        self.assertLess(np.abs(out[100:220,80:160].astype(int)-128).max(),20)
    def test_edge_despill_spares_prop_behind_thin_bezel(self):
        from auto import edge_despill
        f,q=phone(prop=True)
        f[:,181:188]=(60,130,60)          # bezel blurred into the folder: key bridges screen and prop (old12 frame 8)
        out=edge_despill(f,f.copy(),'green',q)
        self.assertTrue(np.array_equal(out[:,181:],f[:,181:]))
        f2,q2=phone(); f2[100:200,181:185]=(90,160,80)   # thin tinted residue on the bezel only
        self.assertFalse(np.array_equal(edge_despill(f2,f2.copy(),'green',q2)[100:200,181:185],f2[100:200,181:185]))
    def test_dim_screen_found(self):
        from auto import screen_quad
        f,q=phone(screen=(60,120,70))     # warm, low-saturation screen: key signal only 50 (new22)
        got=screen_quad(f,'green')
        self.assertIsNotNone(got); self.assertLess(np.abs(got[0]-q).max(),3)
    def test_washed_band_counts_prop_and_skin_do_not(self):
        from auto import tint
        f,q=phone(prop=True)
        f[40:280,160:180]=(190,215,110)   # pale glare band at the screen's right edge
        f[150:200,70:100]=(70,120,140)    # green-lit finger: warm, so not screen
        t=tint(f,'green')
        self.assertTrue(t[100:220,162:178].all())
        self.assertFalse(t[:,195:].any()); self.assertFalse(t[150:200,70:100].any())
    def test_quad_on_frame_edge_rejected(self):
        from auto import qa
        from compose_phone import blend
        f,_=phone(); f[:40,60:181]=(37,211,48)       # screen runs out of the top of the picture
        q=np.float32([[60,0],[180,0],[180,280],[60,280]])   # squashed into the visible part
        ref=(120*240.,2.,np.float32([90,90,90,90]))
        m=qa(f,blend(f,np.full((400,200,3),128,'uint8'),q,'green'),q,'green',ref)
        self.assertFalse(m['ok'])

class V10(unittest.TestCase):
    def test_far_off_side_found_and_snapped(self):
        # v0.9 searched only +-40 px: a side 60 px off had no points and passed as "hidden" (old03 54, new14 12)
        import auto
        f=np.full((900,600,3),(120,110,100),np.uint8); cv.rectangle(f,(80,80),(520,820),(15,15,15),-1)
        cv.rectangle(f,(100,100),(500,800),(40,220,40),-1)
        true=np.float32([[100,100],[500,100],[500,800],[100,800]]); off=true+np.float32([[0,-60],[0,-60],[0,0],[0,0]])
        self.assertGreater(auto.edge_fit(f,off,'green')[0],40)
        self.assertLess(np.abs(auto.snap(f,off,'green')-true).max(),1.5)
    def test_blurred_hand_edge_has_no_green_rim(self):
        # v0.10 kept a lime rim on motion-blurred fingers (old11 56): mixed pixels were either all UI or all plate
        from compose_phone import blend
        f=np.zeros((400,300,3),np.uint8); f[:]=(40,225,35); f[150:400,0:200]=(120,150,200)   # BGR green screen, skin block
        f=cv.GaussianBlur(f,(0,0),8)                                          # a wide motion-blurred edge
        q=np.float32([[10,10],[290,10],[290,390],[10,390]]); out=blend(f,np.full((100,60,3),235,np.uint8),q,'green',True)
        rim=out[120:200,20:180].astype(int)                                   # across the blurred top edge of the hand
        self.assertLess((rim[...,1]-np.maximum(rim[...,0],rim[...,2])).max(),8)   # v0.10: 20
    def test_overfill_is_even_in_the_screen_plane(self):
        # growing in the picture slid the UI toward the near side of a tilted phone (v0.9 review, old12)
        from compose_phone import overfill
        q=np.float32([[100,100],[300,130],[300,470],[100,500]])   # left side nearer the camera
        H=cv.getPerspectiveTransform(np.float32(overfill(q)),np.float32([[0,0],[1,0],[1,1],[0,1]]))
        u=cv.perspectiveTransform(q[None],H)[0]
        self.assertTrue(np.allclose(u,[[.0261,.0261],[.9739,.0261],[.9739,.9739],[.0261,.9739]],atol=1e-3))

class V13(unittest.TestCase):
    def screen(self):
        f=np.full((900,600,3),(200,205,210),np.uint8); cv.rectangle(f,(80,80),(520,820),(15,15,15),-1)
        cv.rectangle(f,(100,100),(500,800),(40,200,40),-1)
        return f,np.float32([[100,100],[500,100],[500,800],[100,800]])
    def test_camera_hole_picks_the_top(self):
        # v0.12 review, b2_18: lying flat, the UI came out upside down; the punch hole marks the phone's top
        import auto
        f,q=self.screen(); ui=np.zeros((1300,600,3),np.uint8)
        self.assertEqual(auto.camera_end(f,q,'green',ui),0)
        cv.circle(f,(300,770),9,(10,10,10),-1); self.assertEqual(auto.camera_end(f,q,'green',ui),-1)
        f,_=self.screen(); cv.circle(f,(300,130),9,(10,10,10),-1); self.assertEqual(auto.camera_end(f,q,'green',ui),1)
    def test_glare_render_keeps_a_dark_thumb(self):
        # v0.12 review, b2_14: a dark, blue-lit thumb is not glare (glare only adds light)
        import auto
        f,q=self.screen(); f[300:420,250:500]=(235,240,238)                   # a bright reflection: becomes UI
        cv.rectangle(f,(200,600),(600,900),(14,4,6),-1)                       # a dark thumb from the bottom right
        o=auto.glare_render(f,np.full((1300,600,3),128,np.uint8),q,'green')
        self.assertLess(o[700:780,300:450].mean(),30)                          # thumb stays dark
        self.assertGreater(o[330:390,300:450].mean(),120)                      # reflection area got the UI
    def test_far_same_colour_prop_is_not_leak(self):
        # v0.12 review, b2_10: a same-colour saucer 1.6x out counted as 9 % leak on a perfect quad
        import auto
        from compose_phone import blend
        f,q=self.screen(); f2=np.full((900,1100,3),(200,205,210),np.uint8); f2[:, :600]=f
        cv.circle(f2,(1000,450),70,(40,200,40),-1)
        r=(cv.contourArea(q),auto.aspect(q),auto.angles(q))
        o=blend(f2,np.broadcast_to(np.uint8(128),(1300,600,3)),q,'green')
        self.assertTrue(auto.qa(f2,o,q,'green',r)['leak']<=auto.LEAK_MAX)
    def test_white_washed_half_is_screen_white_table_is_not(self):
        # v0.12 review, b3_03 / new20: half the screen washed to white; seeds take the whole screen, not the green half
        import auto
        f,q=self.screen(); f[100:450,100:500]=(222,221,215)                    # top half washed out (table is white too)
        t=auto.tint(f,'green')
        self.assertGreater(t[150:400,150:450].mean(),.9); self.assertFalse(t[:60].any())
        r=auto.screen_quad(f,'green'); self.assertTrue(r is None or r[1]<.6*cv.contourArea(q))
        self.assertGreater(auto.screen_quad(f,'green',washed=True)[1],.9*cv.contourArea(q))
    def test_enclosed_marker_hole_gets_ui_finger_from_outside_does_not(self):
        # v0.12 review, b2_08: a ring marker washed out by a reflection stayed as a grey ring on the UI
        from compose_phone import blend
        f,q=self.screen(); cv.circle(f,(300,300),25,(160,168,150),6)          # pale ring, key ~8, inside the screen
        cv.rectangle(f,(250,650),(350,900),(110,140,190),-1)                   # a finger coming in from below
        o=blend(f,np.full((1300,600,3),128,np.uint8),q,'green')
        self.assertLess(np.abs(o[270:330,270:330].astype(int)-128).max(),40)   # ring area is UI grey
        self.assertLess(np.abs(o[700:790,270:330].astype(int)-(110,140,190)).max(),30)   # finger is plate

class V14(unittest.TestCase):
    def test_collapsed_side_rejected_tilt_kept(self):
        # v0.13 review, b3_04 118-119: glare ate half the screen and the quad collapsed into a slanted triangle
        import auto
        rect=np.float32([[0,0],[500,0],[500,1000],[0,1000]]); ref=(cv.contourArea(rect),auto.aspect(rect))
        self.assertTrue(auto.shape_ok(np.float32([[100,0],[400,0],[500,1000],[0,1000]]),ref))   # phone tilted away
        self.assertFalse(auto.shape_ok(np.float32([[0,0],[150,0],[500,1000],[0,1000]]),ref))   # one side collapsed
    def test_ui_video_synced_by_time(self):
        # a 30 fps UI on a 24 fps plate: matched by time, holds its last frame (default), loops, or starts later
        import auto
        self.assertEqual([auto.ui_index(i,24,30,60) for i in (0,24,72)],[0,30,59])
        self.assertEqual(auto.ui_index(72,24,30,60,end='loop'),30)
        self.assertEqual([auto.ui_index(i,24,30,60,start=1.) for i in (0,48)],[0,30])
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'ui.mp4'; vw=cv.VideoWriter(str(p),cv.VideoWriter_fourcc(*'mp4v'),30,(64,128))
            for k in range(30): vw.write(np.full((128,64,3),k*8,np.uint8))
            vw.release()
            U,note=auto.load_ui(p,48,24,100,lang='zh')    # 1 s of UI on a 2 s plate, long side capped at 100
            self.assertEqual(len(U),48); self.assertEqual(U[0].shape,(100,50,3))
            self.assertLess(abs(int(U[12].mean())-15*8),6); self.assertIs(U[40],U[47])   # time-synced, then held
            self.assertIn('停在 UI 最後一格',note)
            self.assertIn('holds its last frame',auto.load_ui(p,48,24,100,lang='en')[1])

class ReportLanguage(unittest.TestCase):
    def test_chinese_system_gets_chinese_everything_else_english(self):
        from report_lang import detect
        for env,want in [({'LANG':'zh_TW.UTF-8'},'zh'),({'LANG':'zh_CN.UTF-8'},'zh'),({'LC_ALL':'zh_HK.UTF-8','LANG':'en_US.UTF-8'},'zh'),
                         ({'LANGUAGE':'zh_TW:en','LANG':'en_US.UTF-8'},'zh'),({'LANG':'en_US.UTF-8'},'en'),({'LANG':'ja_JP.UTF-8'},'en'),
                         ({'LANG':'C.UTF-8','LC_ALL':'POSIX','LANGUAGE':'fr'},'en'),({'CLIPUI_LANG':'en','LANG':'zh_TW.UTF-8'},'en'),
                         ({'CLIPUI_LANG':'zh','LANG':'de_DE.UTF-8'},'zh')]:
            self.assertEqual(detect(env=env),want,env)
        self.assertEqual(detect('en',env={'LANG':'zh_TW.UTF-8'}),'en'); self.assertEqual(detect('zh',env={'LANG':'en_US'}),'zh')

if __name__=='__main__': unittest.main()
