"""一鍵手機螢幕合成＋自動驗收＋逐輪修正。

第一輪： python scripts/auto.py --plate 原片.mp4 --ui 畫面.png --out-dir v1
下一輪： python scripts/auto.py --plate 原片.mp4 --ui 畫面.png --out-dir v2 --prev v1 --seeds 8,60
每輪都產出 report.md（依系統語言：中文系統用中文，其他一律英文；含下一輪建議指令）、review.mp4（左原片／右結果）。
加 --prev 時逐格保留驗收較好的版本，所以下一輪不會比上一輪差（以自動驗收指標而言）。
"""
import argparse, json, os, re, subprocess, sys, threading, weakref
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, cv2 as cv
import phone_track as pt
from plane_lock import plane_lock
from compose_phone import blend, overfill
from phone_ui import encode
import report_lang

STRONG = 100        # 色幕確定像素的門檻（G−max(R,B) 或 B−max(G,R)）
LEAK_MAX = .003     # 手機範圍內露色幕面積比例上限（約 30×30 px 一塊；實拍 01–12 校正）
OVER_MAX = .01      # UI 畫到原片非螢幕處（如同色道具）的面積比例上限
EFFORT_CORE_MAX = .01   # 盡力版（短暫失敗格照樣貼 UI）可容許的成塊漏色比例；超過就改只消色
EDGE_MAX = 1.5     # 看得到的螢幕邊（外側是暗邊框）和四角邊的最大偏差 px。合成時 UI 外擴 5.5%，偏差會被蓋住、漏色驗收
                   # 看不出來，但 UI 內容已經滑動或縮放（v0.8：40 支有 11.5% 的格子超過，舊 07 開頭追蹤器的上邊偏 15 px 以上）
SLIDE_MAX = 2.0    # UI 相對螢幕逐格滑動超過這麼多 px 就列出來（目前只列入報告，不改判；40 支校正後再決定）
STRAY_MAX = .03     # UI 範圍內「不是色幕也不是皮膚」的比例上限（四角框到背景／邊框，或反光沒處理）

_memo = OrderedDict(); _bytes = {}; _lock = threading.Lock()
# Every stage sweeps the whole shot, so a cache of the last few frames misses on every pass (16 frames: the
# key signal was computed 712 times for 141 frames). Keep whole shots, bounded by memory instead (~18 MB a frame
# at 1312×736; 3 shots run side by side on a 32 GB laptop).
if os.environ.get('PHONE_UI_CV_THREADS'): cv.setNumThreads(int(os.environ['PHONE_UI_CV_THREADS']))   # OpenCV 內部執行緒（預設全部核心）
THREADS = int(os.environ.get('PHONE_UI_THREADS', 4))   # 逐格並行的執行緒數（3 支並行時 4 × 3 ≈ 16 執行緒）
MEMO_BYTES = float(os.environ.get('PHONE_UI_MEMO_GB', 4))*2**30
def _nbytes(v):
    return v.nbytes if isinstance(v, np.ndarray) else sum(_nbytes(x) for x in v) if isinstance(v, tuple) else 0
def _drop(k):
    with _lock:
        _memo.pop(k, None); _bytes.pop(k, None)
def memo(f, tag, make):
    """Per-frame cache of plate-only results (the plate never changes, so each is computed once). Keyed by the
    frame object and dropped when it is freed, so a reused id never reads stale data. Callers must not modify
    what it returns. Thread-safe; two threads may both compute a missing entry (same result)."""
    k = id(f)
    with _lock:
        if k not in _memo:
            _memo[k] = {}; _bytes[k] = 0
            weakref.finalize(f, _drop, k)
        _memo.move_to_end(k); d = _memo[k]
        if tag in d: return d[tag]
    v = make()
    with _lock:
        if k in _memo and tag not in _memo[k]:
            _memo[k][tag] = v; _bytes[k] += _nbytes(v)
            while sum(_bytes.values()) > MEMO_BYTES and len(_memo) > 1:
                old = next(iter(_memo))
                if old == k: _memo.move_to_end(k); old = next(iter(_memo))
                _memo.pop(old); _bytes.pop(old)
    return v

def pick(lab, ids):
    """= np.isin(lab, ids) for a label image, via a lookup table (np.isin sorts every pixel)."""
    lut = np.zeros(int(lab.max())+1, bool); ids = np.asarray(ids, np.int64).ravel()
    lut[ids[(ids >= 0) & (ids < lut.size)]] = True
    return lut[lab]

def _sig(f, key):
    if key == 'green': return f[..., 1].astype(np.int16)-np.maximum(f[..., 0], f[..., 2])
    return f[..., 0].astype(np.int16)-np.maximum(f[..., 1], f[..., 2])

def sig(f, key):
    """色度：G−max(R,B)（綠幕）或 B−max(G,R)（藍幕）。同一格只算一次（呼叫端不可改寫回傳值）。"""
    return memo(f, ('sig', key), lambda: _sig(f, key))

def hull_of(mask):
    """遮罩所有像素的凸包（只用外輪廓點算，結果和用全部像素相同，快很多）；沒有像素回 None。"""
    cs = cv.findContours(mask.astype(np.uint8), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    return cv.convexHull(np.vstack(cs)) if cs else None

def S(f, key):
    """這一格的「亮色幕」門檻：一般 100；色幕本身偏暗（暖光、側轉、微距）時降到該格色幕峰值的 55%，最低 45（暖光片 new22：峰值 105，玻璃上的日光暈約 50–70，七成會把螢幕一角切掉）。
    每格各算一次，所以同一支片子裡亮暗不同的格子各自適用。"""
    def make():
        s = sig(f, key); v = s[s > 30]
        return float(np.clip(.55*np.percentile(v, 99), 45, STRONG)) if v.size > .002*s.size else float(STRONG)
    return memo(f, ('S', key), make)

def L(f, key):
    """成品裡仍算「露色幕」的門檻，隨該格亮色幕門檻等比例（100 → 60）。"""
    return .6*S(f, key)

def screen_quad(f, key, allow_border=False, thr=None, merge=False, washed=False):
    """完整、未碰畫面邊緣的亮色幕 → (四角, 面積)；不合格回 None。
    allow_border=True 時接受被畫面邊緣切到一角的螢幕（四邊形會把被切掉的角補回來），只當候選、交給驗收判斷。
    washed=True 時連反光沖淡的淡色幕（tint）一起算進螢幕。"""
    h, w = f.shape[:2]
    thr = S(f, key) if thr is None else thr
    m = (sig(f, key) > thr) | (tint(f, key) if washed else False)
    m = cv.morphologyEx(m.astype(np.uint8), cv.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    cs = cv.findContours(m, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)[0]
    if not cs: return None
    c = max(cs, key=cv.contourArea); area = cv.contourArea(c)
    if merge:   # glare can cut the screen into pieces: take the hull of every sizable piece together
        parts = [x for x in cs if cv.contourArea(x) >= .05*area]; c = np.vstack(parts); area = sum(cv.contourArea(x) for x in parts)
    hull = cv.convexHull(c)[:, 0, :].astype(np.float32)
    touches = hull[:, 0].min() < 3 or hull[:, 1].min() < 3 or hull[:, 0].max() > w-4 or hull[:, 1].max() > h-4
    if area < .02*h*w or (touches and not allow_border):
        return None
    q = np.float32(cv.approxPolyN(hull[None], 4, ensure_convex=True)[0]) if hasattr(cv, 'approxPolyN') \
        else cv.boxPoints(cv.minAreaRect(hull))
    q = q[np.argsort(np.arctan2(*(q-q.mean(0))[:, ::-1].T))]
    q = np.roll(q, -int(np.argmin(q.sum(1))), 0).astype(np.float32)
    # ponytail: TL = smallest x+y here; orient()/--ui-turn then pick which side is the UI top (landscape default: left)
    if not cv.isContourConvex(q) or (area < .85*cv.contourArea(q) and not (touches or merge)): return None   # 被遮住或不完整
    return q, area

def runs(idx, gap=3):
    """連續格號 → [(起, 迄)]，間隔 ≤gap 格視為同一段（gap=1：只算真正連續）。"""
    out = []
    for i in idx:
        if out and i-out[-1][1] <= gap: out[-1][1] = i
        else: out.append([i, i])
    return [tuple(x) for x in out]

def track_segment(F, a, b, seeds_q, key):
    """在 [a,b] 內以各種子幀（{格: 四角}）前後追蹤，回傳 {格: 四角}、失鎖格。"""
    seeds = sorted(seeds_q); quads = {}; lost = []
    cuts = [a] + [(s0+s1)//2+1 for s0, s1 in zip(seeds, seeds[1:])] + [b+1]
    for s, lo, hi in zip(seeds, cuts, cuts[1:]):
        q0 = seeds_q[s]
        # sigma=0: no pose smoothing inside the tracker. It lags a turning phone (old01 98–102: the quad's
        # rotation trailed the screen by several px) and every edge snap downstream is regularised toward it.
        fw, rf, _ = pt.track(F[s:hi], q0, key, sigma=0)
        back = F[s:lo-1:-1] if lo > 0 else F[s::-1]
        bw, rb, _ = pt.track(back, q0, key, sigma=0)
        for k, q in enumerate(fw): quads[s+k] = q
        for k, q in enumerate(bw): quads[s-k] = q
        lost += [s+k for k in rf['unreliable_frames']] + [s-k for k in rb['unreliable_frames']]
    ids = list(range(a, b+1))
    locked, _ = plane_lock([F[i] for i in ids], [quads[i] for i in ids], key)
    return {i: q for i, q in zip(ids, locked)}, sorted(set(lost))

def aspect(q):
    """螢幕長邊／短邊（以 UI 正向的上下邊與左右邊平均長度計）。"""
    tall = (np.linalg.norm(q[3]-q[0])+np.linalg.norm(q[2]-q[1]))/2
    wide = (np.linalg.norm(q[1]-q[0])+np.linalg.norm(q[2]-q[3]))/2
    return float(tall/max(wide, 1e-6))

def angles(q):
    """四個內角（度），依 TL、TR、BR、BL。"""
    v = np.roll(q, -1, 0)-q; u = np.roll(q, 1, 0)-q
    cos = np.sum(v*u, 1)/np.maximum(np.linalg.norm(v, axis=1)*np.linalg.norm(u, axis=1), 1e-6)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))

def shape_ok(q, ref):
    """四角沒塌成細條、沒縮成一點、沒變矮胖、沒塌成三角斜塊：內角 30°–150°，對邊長比 ≥ 0.52，面積 ≥ 種子一成，長寬比 ≥ 種子七成
    （側轉只會讓螢幕變窄、長寬比變大；反光吃掉半個螢幕時四角會縮成矮胖形或單邊塌成三角，這裡擋下）。"""
    v = np.roll(q, -1, 0)-q; u = np.roll(q, 1, 0)-q
    elen = np.linalg.norm(v, axis=1)
    cos = np.sum(v*u, 1)/np.maximum(elen*np.linalg.norm(u, axis=1), 1e-6)
    opp_tb = min(elen[0], elen[2]) / max(elen[0], elen[2], 1e-6)
    opp_lr = min(elen[1], elen[3]) / max(elen[1], elen[3], 1e-6)
    return bool(np.all(np.abs(cos) < .866) and min(opp_tb, opp_lr) >= .52 and cv.contourArea(q) >= .1*ref[0] and aspect(q) >= .7*ref[1])

def screen_blob(raw, key, q):
    """原片裡和這組四角重疊最多的那塊亮色幕（= 真正的螢幕），以及全部亮色幕。"""
    h, w = raw.shape[:2]
    inner = np.zeros((h, w), np.uint8); cv.fillConvexPoly(inner, np.rint(q).astype(np.int32), 1)
    strong, n, lab, st = strong_cc(raw, key)
    ov = np.bincount(lab[inner > 0], minlength=n); ov[0] = 0
    if not ov.max():   # quad misses the screen entirely: the phone is always in shot, so take the biggest key blob
        ov = st[:, 4].copy(); ov[0] = 0
    cid = int(ov.argmax()) if ov.max() else 0
    screen = memo(raw, ('screen', key, cid), lambda: lab == cid) if cid else np.zeros((h, w), bool)
    return screen, strong, inner, cid

def strong_cc(raw, key):
    """這一格的亮色幕遮罩與連通區（label, stats）。只跟原片有關，每格算一次。"""
    def make():
        strong = (sig(raw, key) > S(raw, key)).astype(np.uint8)
        n, lab, st, _ = cv.connectedComponentsWithStats(strong)
        return strong, n, lab, st
    return memo(raw, ('cc', key), make)

def tint(raw, key):
    """淡色幕：反光把色幕沖淡成亮的淡綠／淡藍（訊號只有 12–60，低於漏色門檻）。只算和亮色幕相連、亮、不偏暖的部分：
    黑邊框把同色道具隔開（舊 12 文件夾），偏暖排除指腹溢色（新 05）。舊 08 側邊的淡青反光帶就是這種。"""
    def make():
        r = raw.astype(np.int16); lum = cv.cvtColor(raw, cv.COLOR_BGR2GRAY)
        warm = r[..., 2]-(r[..., 0] if key == 'green' else r[..., 1]) > 10
        # ponytail: fixed brightness 120 — glare is bright; a dim-lit tinted screen would need a relative cut
        weak = (sig(raw, key) > 12) & (lum > 120) & ~warm
        strong = strong_cc(raw, key)[0] > 0
        # Washed out all the way to white (v0.12 review, b3_03: half the screen at lum 218, B/G/R 222/221/210, no key
        # left): brighter than the screen and colourless. The black bezel still parts it from a white table or wall.
        _, lab = cv.connectedComponents((weak | strong).astype(np.uint8))
        ids = np.unique(lab[strong]); ids = ids[ids > 0]
        m = pick(lab, ids) & weak & ~strong
        ls = float(np.median(lum[strong])) if strong.any() else 255.
        white = (lum > max(130., 1.3*ls)) & (r.max(2)-r.min(2) < 40) & ~warm & ~weak & ~strong
        if white.any() and strong.any():
            # Joined to the screen through any greenish pixel (the pale-to-green band is dimmer than `weak`), and only
            # while enclosed: a white table or wall reached across the bezel touches the picture edge (b2_10, old12).
            n, lab = cv.connectedComponents((white | ((sig(raw, key) > 12) & ~warm) | strong).astype(np.uint8))
            wl = np.bincount(lab[white], minlength=n); sl = np.bincount(lab[strong], minlength=n)
            rim = np.zeros(n, bool); rim[np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))] = True
            good = (sl > 0) & (wl > 0) & ~rim & (wl <= 10*sl); good[0] = False
            if good.any(): m |= good[lab] & white
        return m
    return memo(raw, ('tint', key), make)

def qa(raw, out, q, key, ref, glare=False, fast=False, ignore=None):
    """逐格驗收這一版四角 → dict(leak, cover, shape, fit, ok)。三項都量『這一版的四角』，所以都能抓到四角跑掉。"""
    h, w = raw.shape[:2]
    screen, strong, inner, cid = screen_blob(raw, key, q)
    # Leaks count on the real screen even outside the quad (a drifted quad hides its own leak);
    # separate keyed lights or props elsewhere are ignored.
    c = q.mean(0); hug = np.zeros((h, w), np.uint8); cv.fillConvexPoly(hug, np.rint(c+(q-c)*1.15).astype(np.int32), 1)
    # Also bright key right around the quad even if glare or blur split it from the main screen piece
    # (bright only: dull same-colour props next to the phone are not counted).
    # Big bright-key pieces anywhere are screen too: the phone is always in shot, and a palm or thumb can cut the
    # screen into pieces that no longer touch the quad. Pieces of another colour (lights) or tiny glints are ignored.
    # Everything below that depends only on the plate and on which piece is the screen is computed once per frame.
    same_colour, lab_s, keep, cents = memo(raw, ('zone', key, cid, ref[0]), lambda: _screen_colour(raw, key, cid, ref))
    # ...but only pieces near the phone (touching the quad grown 1.3x): a palm or glare cuts the screen inside it, while a
    # same-colour prop further out is not screen (v0.12 review, b2_10 0-16: a blue saucer 1.6x out counted as 9 % leak
    # on a perfectly placed quad, so 17 frames went dark).
    near = ()
    g13 = np.zeros((h, w), np.uint8); cv.fillConvexPoly(g13, np.rint(c+(q-c)*1.3).astype(np.int32), 1)
    if keep:
        # ...and pieces further out along the phone's long axis, within the screen length this quad may be missing
        # (its area against the seed's): a thumb across the glass cuts the rest off there (new20 58-62, b3_03 76-79:
        # 0.1-0.3 across, 1.4-1.46 along), while b2_10's saucer sits beside the phone (1.36 across).
        if cents:
            Hq = cv.getPerspectiveTransform(np.float32(q), np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]))
            ext = max(0., ref[0]/max(cv.contourArea(q), 1.)-1.)+.15; tall = aspect(q) >= 1
            for j, cxy in cents.items():
                u, v = cv.perspectiveTransform(np.float32([[cxy]]), Hq)[0, 0]
                a_, l_ = (u, v) if tall else (v, u)
                if np.isfinite(u) and np.isfinite(v) and -.15 <= a_ <= 1.15 and -ext <= l_ <= 1+ext: near = near+(j,)
            near = tuple(sorted(set(near)))
    conn = memo(raw, ('conn', key, cid, near), lambda: cv.dilate(connected_key(raw, key, screen | (pick(lab_s, near) if near else False), L(raw, key)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    zone = conn | (inner > 0) | ((hug > 0) & (strong > 0) & same_colour)
    so = _sig(out, key)
    if ignore is not None: so = np.where(ignore, 0, so)   # the real UI's own key-coloured pixels (final check)
    lk = ((so > L(raw, key)) & zone).astype(np.uint8)
    leak = float(lk.sum())/max(int(zone.sum()), 1)
    # Glare-washed screen left uncovered (a quad fitted to the bright key only misses it; old08 88-104).
    tl = (tint(raw, key) & ((hug > 0) | (inner > 0)) & (so > 12)).astype(np.uint8)
    tinted = float(cv.erode(tl, np.ones((7, 7), np.uint8)).sum())/max(int(zone.sum()), 1)
    # Of that, plate pixels that were full-strength key: an uncovered strip (drift), not glare-tinted screen.
    leak_strong = float(((lk > 0) & (strong > 0)).sum())/max(int(zone.sum()), 1)
    # What survives a 3 px erosion is a real gap (drifted UI); thinner residue is motion-blur / edge fringe.
    core = float(cv.erode(lk, np.ones((7, 7), np.uint8)).sum())/max(int(zone.sum()), 1)
    cover = float((strong & inner).sum())/max(int(inner.sum()), 1)
    # Fit is judged only when the screen is fully visible (no hand, glare or frame edge cutting it):
    # then the quad must match its outline. Occluded screens rely on leak + shape instead.
    fit = True
    ys, xs = np.nonzero(screen)
    # Screen cut by the picture edge: the visible part is fully covered whatever the hidden corners do, so the
    # quad's shape is held to the seed's (corner angles within 12°; pushing in or tilting changes them only a little).
    cut = bool(len(xs)) and (xs.min() <= 2 or ys.min() <= 2 or xs.max() >= w-3 or ys.max() >= h-3)
    # Only when ≥5 % of the quad lies outside the picture: if (almost) all of it is visible, the outline check below
    # pins the shape (old03 pushed in, cut by a sliver on each side: 98-99 % visible, angles legitimately 65/120°;
    # new13's skewed quads were only 39-46 % visible).
    hidden = 1-float(inner.sum())/max(float(cv.contourArea(q)), 1.)
    # When only moderately cut (hidden <= 35 %, e.g. b2_18 f87-96 rotating past top edge), perspective tilt can reach ~20°;
    # deeply cut quads (hidden > 35 %, e.g. new13) stay tight at 12° so hidden ends cannot skew wildly.
    ang_lim = 22. if hidden <= .35 else 12.
    if cut and hidden > .05 and len(ref) > 2 and ref[2] is not None and np.abs(angles(q)-ref[2]).max() > ang_lim: fit = False
    # A screen cut by the picture edge is judged on its visible part: the quad is clipped by the frame too, so a quad
    # that is too wide or shifted sideways still shows (only the hidden ends are free).
    if len(xs):
        hull = hull_of(screen)
        ha = cv.contourArea(hull)
        if ha > .6*ref[0] and len(xs)/ha > .92:
            hm = np.zeros((h, w), np.uint8); cv.fillConvexPoly(hm, hull, 1)
            # .9 when cut: with the ends hidden, only the visible sides constrain the quad, so they must match closely
            fit = fit and (hm & inner).sum()/max(int((hm | inner).sum()), 1) >= (.9 if cut else .8)
    # Overpaint: UI painted where the plate is not screen (e.g. a dull green prop next to the phone got keyed).
    # Hands are untouched by the keyer, so occlusion does not count here.
    # Screen area = convex hull of every bright-key piece under this quad, plus 10 px. The hull keeps glare bands
    # and finger gaps inside the screen; the 10 px keeps motion-blur fringe; a same-colour prop beside the phone
    # stays outside and counts as overpaint.
    _, _, lab, _ = strong_cc(raw, key)
    ids = tuple(np.unique(lab[(inner > 0) & (lab > 0)]).tolist())
    def make():
        area_mask = np.zeros((h, w), np.uint8)
        # incl. dimmer key joined to those pieces (a sun-glow corner of a warm-lit screen, new22); a prop across
        # the black bezel stays separate (bezel 18-40 < L, shot 12)
        if ids:
            sel = connected_key(raw, key, pick(lab, ids), L(raw, key))
            # plus the glare-washed part of this screen (new26: a sweep washes out half of it)
            t = tint(raw, key); _, lt = cv.connectedComponents((t | sel).astype(np.uint8))
            keep = np.unique(lt[sel]); sel = sel | (pick(lt, keep[keep > 0]) & t)
            cv.fillConvexPoly(area_mask, hull_of(sel), 1)
        return (cv.dilate(area_mask, cv.getStructuringElement(cv.MORPH_ELLIPSE, (21, 21))) == 0,
                cv.dilate(area_mask, np.ones((11, 11), np.uint8)) > 0)
    not_screen, in_hull = memo(raw, ('hull', key, ids), make)
    # 10 px only: the phone's black bezel is about that wide, so UI that crosses the bezel onto a same-colour prop
    # behind the phone (shot 12's green folder) is counted. Painting is checked everywhere, not only inside the quad:
    # blend() overfills the quad a little and that ring must not reach a prop either.
    # Stray: under the UI (quad shrunk 5 % to skip the bezel) the plate is neither key nor skin. Outside the screen
    # hull that means the quad sits on background/bezel (wrong geometry, even if the keyer hides it); inside the
    # hull it is glare or something in front of the glass, which only the glare render (glare=True) may cover.
    c = q.mean(0); core95 = np.zeros((h, w), np.uint8); cv.fillConvexPoly(core95, np.rint(c+(q-c)*.95).astype(np.int32), 1)
    st = memo(raw, ('notkey', key), lambda: (sig(raw, key) < L(raw, key)) & ~skin_mask(raw)) & (core95 > 0)
    n95 = max(int(core95.sum()), 1)
    # Inside the screen, far darker than the screen is a hand in front of the glass (glass and glare only add light):
    # a thumb in a dark room is not skin by colour (v0.12 review, b2_14 76-102: 3.1-3.6 % stray on a perfect quad).
    # Outside the screen's hull a dark patch still counts: there it is bezel or background under a misplaced quad.
    dk = memo(raw, ('dark', key), lambda: cv.cvtColor(raw, cv.COLOR_BGR2GRAY) < .45*float(np.median(cv.cvtColor(raw, cv.COLOR_BGR2GRAY)[strong > 0])) if strong.any() else np.zeros((h, w), bool))
    stray_out = float((st & ~in_hull).sum())/n95; stray_in = float((st & in_hull & ~dk).sum())/n95
    # Plate under the UI washed out by glare (pale key): the glare render is worth a try even when little of it is
    # 'neither key nor skin' (v0.12 review, b3_08 168-173: right quad, only a pale corner left, 1.0-1.3 % tint)
    washed = float((tint(raw, key) & (core95 > 0)).sum())/n95
    changed = np.abs(out.astype(np.int16)-raw).max(2) > 40
    over = float((changed & not_screen).sum())/max(int(inner.sum()), 1)
    # A side lying along the picture border is the frame edge cutting the screen, never the screen's own edge:
    # the UI would be squashed into the visible part (shot new13 pushing past the top and bottom).
    on_border = any((abs(p0[1]) < 2 and abs(p1[1]) < 2) or (abs(p0[1]-(h-1)) < 2 and abs(p1[1]-(h-1)) < 2) or
                    (abs(p0[0]) < 2 and abs(p1[0]) < 2) or (abs(p0[0]-(w-1)) < 2 and abs(p1[0]-(w-1)) < 2)
                    for p0, p1 in zip(q, np.roll(q, -1, 0)))
    shape = shape_ok(q, ref) and not on_border
    stray = stray_out if glare else stray_out+stray_in
    # fast=True: the phone moves >20 px/frame, so motion blur smears background into the quad; stray is recorded
    # but not enforced (leak, overpaint and shape still are).
    edge, edge_sides = edge_fit(raw, q, key)   # UI 真的釘在螢幕上：看得到的邊都貼著真實螢幕邊
    return dict(leak=leak, leak_strong=leak_strong, core=core, tint=tinted, cover=cover, over=over, stray=stray, stray_in=stray_in, washed=washed, edge=edge, edge_sides=edge_sides, shape=shape, fit=bool(fit),
                fast=fast, ok=bool(shape and fit and leak <= LEAK_MAX and tinted <= LEAK_MAX and over <= OVER_MAX and edge <= EDGE_MAX and (fast or stray <= STRAY_MAX)))

def _screen_colour(raw, key, cid, ref):
    """(和螢幕同色的像素, 亮色幕連通區 label, 和螢幕同色的大塊編號)：qa() 用，只跟原片與哪塊是螢幕有關。"""
    h, w = raw.shape[:2]
    _, _, lab_s, _ = strong_cc(raw, key); keep = []; same_colour = np.zeros((h, w), bool)
    if cid:                                           # same colour as the screen: a coloured light is not
        _, nb, lab_s, st_s = strong_cc(raw, key)
        # mean colour of every bright-key piece at once
        sums = np.stack([np.bincount(lab_s.ravel(), weights=raw[..., c].ravel(), minlength=nb) for c in range(3)], 1)
        cm = sums/np.maximum(st_s[:, 4:5], 1); cm = cm/np.maximum(cm.sum(1, keepdims=True), 1e-9)
        x = raw.astype(np.float32); px = x/np.maximum(x.sum(2, keepdims=True), 1)   # computed once: 'zone' is cached
        # "Same colour" = the key channel's share of the colour is at least the screen's own share minus 0.1.
        # Purer key (an unglared corner) counts; a light of another hue or a glare-washed patch does not.
        # ...and the hue of the other two channels (red share of red+other) is close: a purple light next to a
        # blue screen has plenty of blue but far more red than the screen.
        kc = 1 if key == 'green' else 0; oc = [x for x in range(3) if x != kc]
        hue = lambda v: v[..., oc[1]]/np.maximum(v[..., oc[0]]+v[..., oc[1]], 1e-6)   # red/(red+other)
        rc = cm[cid]; ref_k, ref_h = rc[kc], float(hue(rc))
        same_colour = (px[..., kc] >= ref_k-.1) & (np.abs(hue(px)-ref_h) < .2)
        hj = hue(cm)
        keep = [j for j in range(1, nb) if st_s[j, 4] >= .005*ref[0] and cm[j, kc] >= ref_k-.1 and abs(float(hj[j])-ref_h) < .2]
        cents = {j: np.argwhere(lab_s == j).mean(0)[::-1] for j in keep if j != cid}   # (x, y)
        return same_colour, lab_s, keep, cents
    return same_colour, lab_s, keep, {}

def skin_mask(img):
    r = img.astype(np.int16)
    return (r[..., 2]-r[..., 0] > 6) & (r[..., 2] >= r[..., 1])     # warm (R>B, R≥G), incl. skin in shade

def glare_render(raw, ui, q, key, fg_despill=False, despill_zone=None):
    """反光處理：螢幕外框內「不是色幕也不是皮膚」的反光一樣換成 UI，再把反光亮度以濾色（screen）疊回，像玻璃上的反光。"""
    h, w = raw.shape[:2]
    screen, strong, _, _ = screen_blob(raw, key, q)
    _, _, lab, _ = strong_cc(raw, key)
    inner = np.zeros((h, w), np.uint8); cv.fillConvexPoly(inner, np.rint(q).astype(np.int32), 1)
    ids = np.unique(lab[(inner > 0) & (lab > 0)]); hull = np.zeros((h, w), np.uint8)
    if len(ids):   # the washed-out (tint) part is screen too: old08's pale side band lies outside the bright pieces
        cv.fillConvexPoly(hull, hull_of(pick(lab, ids) | (tint(raw, key) & (inner > 0))), 1)
    c = q.mean(0); core = np.zeros((h, w), np.uint8); cv.fillConvexPoly(core, np.rint(c+(q-c)*.97).astype(np.int32), 1)
    s = sig(raw, key); lum = cv.cvtColor(raw, cv.COLOR_BGR2GRAY).astype(np.float32); scr_px = (strong > 0) & (inner > 0)
    lum_s = float(np.median(lum[scr_px])) if scr_px.any() else 0.
    # Fill with this screen's own key colour, and count as glare everything under half its key strength. blend() keeps
    # only key above 40 % of the median inside the quad; a fixed, more saturated fill (sig 163 against a real ~100)
    # raised that cut above the washed-out key beside the glare, left as pale green / grey blocks on the UI
    # (v0.12 review: b2_04 125-131, b3_04 96-100, sig 33-60 there).
    keycol = np.median(raw[scr_px], 0).astype(np.float32) if scr_px.any() else np.float32((37, 211, 48) if key == 'green' else (220, 60, 40))
    thr = max(L(raw, key), .5*float(np.median(s[scr_px]))) if scr_px.any() else L(raw, key)
    # Skin lit green by the screen has G > R and fails skin_mask (new05 macro fingertip): keep anything warm that
    # touches skin as plate, otherwise the finger's underside is painted over as glare.
    sk = skin_mask(raw); r = raw.astype(np.int16)
    warmish = (r[..., 2]-r[..., 0] > 6) & (s < thr)
    _, lab_w = cv.connectedComponents((warmish | sk).astype(np.uint8))
    ids_w = np.unique(lab_w[sk]); ids_w = ids_w[ids_w > 0]
    # ...but a bright yellow-green reflection that merely touches a finger is still glare (old08 116–145: lum 180–235
    # against a 120 screen, G−R 14–55, left as a loud yellow-green blob). The green-lit underside of a finger is shaded
    # skin no brighter than the screen (new05: 65–104 against 82); a warm highlight on skin has G ≤ R.
    pale = (r[..., 1]-r[..., 2] > 8) & (lum > 1.25*lum_s) if scr_px.any() else np.zeros((h, w), bool)
    near_skin = pick(lab_w, ids_w) & ~sk & ~pale
    # Glare only adds light: far darker than the screen is a hand or object in front of it, not a reflection
    # (v0.12 review, b2_14 80-92: a thumb in a dark room, lum 3-7 against 90, blue-lit so not skin, painted over as UI).
    # Tiny dark strokes completely enclosed inside `core` (not touching core's border) are tracking markers inside glare
    # (e.g. b3_08 f159 top-right circle marker), never a hand entering from the edge — let glare_render cover them.
    dark = lum < .45*lum_s
    if dark.any():
        dk_in = (dark & (core > 0)).astype(np.uint8)
        border = (core > 0) & (cv.erode(core, np.ones((5, 5), np.uint8)) == 0)
        nd, lab_d, st_d, _ = cv.connectedComponentsWithStats(dk_in)
        touch = set(np.unique(lab_d[border]).tolist())
        max_mk = max(120, int(.015 * max(int(core.sum()), 1)))
        for j in range(1, nd):
            if j not in touch and st_d[j, 4] <= max_mk:
                dark[lab_d == j] = False
    g = (s < thr) & ~sk & ~near_skin & ~dark & (core > 0) & (hull > 0)
    g = cv.morphologyEx(g.astype(np.uint8), cv.MORPH_OPEN, np.ones((3, 3), np.uint8))   # no isolated specks
    g = cv.morphologyEx(g, cv.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0                # no pinholes
    # Soft edge: UI and reflection fade in over ~2 px instead of a hard cut-out (old08 blue hook, new05 white chunks)
    gw = cv.GaussianBlur(g.astype(np.float32), (0, 0), 1.5) * (core > 0)
    fake = (raw*(1-gw[..., None])+keycol*gw[..., None]).astype(np.uint8)
    o = blend(fake, ui, q, key, fg_despill, despill_zone).astype(np.float32)
    # Close tiny dark marker strokes (+ / corner circles) out of the glare luminance map so markers never imprint as ghost
    # patterns onto the glass reflection layer (e.g. b3_04 f96), while preserving smooth sky/window/tree reflections.
    lum_refl = cv.morphologyEx(lum, cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_ELLIPSE, (13, 13)))
    refl = (np.clip((lum_refl-70)/185, 0, 1)*.55*gw)[..., None]
    o = 255-(255-o)*(1-refl)
    return np.clip(o, 0, 255).astype(np.uint8)

def biggest_blob_box(f, key):
    """最大一塊亮色幕的外框 (x0, y0, x1, y1)；沒有就 None。"""
    _, n, lab, st = strong_cc(f, key)
    if n < 2: return None
    x, y, bw, bh, _ = st[1+int(np.argmax(st[1:, 4]))]
    return np.float32([x, y, x+bw-1, y+bh-1])

def markers_in(f, key, q):
    """定位標記（tools/定位螢幕_*.png 的深綠記號）在四角內的中心點：仍是色幕、但比周圍螢幕暗一截的小塊。沒有螢幕回 None。"""
    h, w = f.shape[:2]; s = sig(f, key); lum = gray(f); c = q.mean(0)
    inner = np.zeros((h, w), np.uint8); cv.fillConvexPoly(inner, np.rint(c+(q-c)*.95).astype(np.int32), 1)
    scr = (s > S(f, key)) & (inner > 0)
    if scr.sum() < 500: return None
    dark = (inner > 0) & (s > 25) & (lum < .78*float(np.median(lum[scr])))
    n, _, st, cen = cv.connectedComponentsWithStats(dark.astype(np.uint8))
    keep = (st[1:, 4] >= 12) & (st[1:, 4] <= .01*float(inner.sum()))
    return np.float32(cen[1:][keep])

def marker_step(fj, fi, qj, key):
    """把第 j 格的四角用螢幕上的定位標記帶到第 i 格（光流＋RANSAC 單應性，完整 8 自由度透視）。標記剛性地貼在玻璃上
    （2026-12-08 標記測試包：逐格一個平面就能解釋到 0.1–0.6 px），所以邊被擋住、手機平躺時一樣準。標記不夠回 None；
    沒有標記的影片永遠回 None，照舊用邊緣追蹤。"""
    qj = np.float32(qj); p = markers_in(fj, key, qj)
    if p is None or len(p) < 8: return None
    gj, gi = (np.clip(gray(x), 0, 255).astype(np.uint8) for x in (fj, fi))
    p1, s1, _ = cv.calcOpticalFlowPyrLK(gj, gi, p[:, None], None, winSize=(21, 21), maxLevel=3)
    p0, s0, _ = cv.calcOpticalFlowPyrLK(gi, gj, p1, None, winSize=(21, 21), maxLevel=3)
    good = (s1.ravel() == 1) & (s0.ravel() == 1) & (np.linalg.norm(p0[:, 0]-p, axis=1) < 1.)   # forward-backward check
    if good.sum() < 8: return None
    H, m = cv.findHomography(p[good], p1[good, 0], cv.RANSAC, 2.)
    if H is None or m.sum() < 8 or m.mean() < .6: return None
    return cv.perspectiveTransform(qj[None], H)[0]

def shift_to(fi, fj, qj, key, pred=None):
    """把相鄰格 j 的四角移到第 i 格：只用沒碰到畫面邊緣的螢幕外框邊對齊（進出畫面時仍有效）。
    某一軸兩邊都沒被切到 → 也量出縮放（推近拉遠）；某一軸兩端都被畫面切掉 → 那一軸沿用外推的位置 pred，
    四角可以落在畫面外（手機超出畫面時 UI 不會被壓進看得到的部分）。"""
    bi, bj = biggest_blob_box(fi, key), biggest_blob_box(fj, key)
    if bi is None or bj is None: return None
    h, w = fi.shape[:2]
    free = [a and b for a, b in zip([bi[0] > 2, bi[1] > 2, bi[2] < w-3, bi[3] < h-3], [bj[0] > 2, bj[1] > 2, bj[2] < w-3, bj[3] < h-3])]
    s = [(bi[hi]-bi[lo])/max(bj[hi]-bj[lo], 1) for lo, hi in ((0, 2), (1, 3)) if free[lo] and free[hi]]
    s = float(np.mean(s)) if s else 1.
    c = qj.mean(0); q = (qj-c)*s+c                    # scaled about its own centre, then placed per axis
    d = []
    for axis, (lo, hi) in enumerate([(0, 2), (1, 3)]):
        # where the visible free side of j lands after scaling, vs where it is in i
        cands = [bi[k]-(c[axis]+(bj[k]-c[axis])*s) for k in (lo, hi) if free[k]]
        if cands: d.append(float(np.mean(cands)))
        elif pred is not None: d.append(float(pred.mean(0)[axis]-c[axis]))
        else: return None
    return (q+np.float32(d)).astype(np.float32)

def from_sides(f, key, ratio, pred):
    """螢幕某一軸兩端都被畫面切掉、另一軸兩側都看得到時（手機大過畫面）：對兩條看得到的側邊擬合直線，
    用種子的長寬比把長度補回畫面外；中心沿用 pred（前後格外推）在長軸上的位置。回傳四角或 None。"""
    _, n, lab, st = strong_cc(f, key)
    if n < 2: return None
    j = 1+int(np.argmax(st[1:, 4])); x, y, bw, bh, _ = st[j]; h, w = f.shape[:2]
    m = lab == j
    # one axis cut at one or both ends, the other axis free on both sides
    cut_y = (y <= 2 or y+bh >= h-3) and x > 2 and x+bw < w-3
    cut_x = (x <= 2 or x+bw >= w-3) and y > 2 and y+bh < h-3 and not cut_y
    if not (cut_x or cut_y): return None
    if cut_x: m = m.T                                                  # work as if the long axis were vertical
    top_free, bot_free = (x > 2, x+bw < w-3) if cut_x else (y > 2, y+bh < h-3)
    first, last = (x, x+bw-1) if cut_x else (y, y+bh-1)
    rows = np.nonzero(m.any(1))[0]; rows = rows[len(rows)//10: len(rows)-len(rows)//10]   # skip the cut ends
    if len(rows) < 20: return None
    lo = np.array([np.argmax(m[r]) for r in rows]); hi = np.array([m.shape[1]-1-np.argmax(m[r][::-1]) for r in rows])
    a1, b1 = np.polyfit(rows, lo, 1); a2, b2 = np.polyfit(rows, hi, 1)
    a = (a1+a2)/2; u = np.float32([a, 1])/np.hypot(a, 1)              # long-axis direction (x per y, y)
    ym = float(rows.mean()); wid = abs((a2-a1)*ym+b2-b1)/np.hypot(a, 1); L = wid*max(ratio, 1/ratio)
    # centre along the long axis: from the visible end if there is one, else the neighbours' motion
    half = L/2*u[1]
    if top_free: yc = first+half
    elif bot_free: yc = last-half
    elif pred is not None: yc = float((pred.mean(0)[0] if cut_x else pred.mean(0)[1]))
    else: return None
    xl, xr = a1*yc+b1, a2*yc+b2
    c = np.float32([(xl+xr)/2, yc]); v = np.float32([1, -a])/np.hypot(a, 1)
    q = np.float32([c-u*L/2-v*wid/2, c-u*L/2+v*wid/2, c+u*L/2+v*wid/2, c+u*L/2-v*wid/2])
    return q[:, ::-1][[0, 3, 2, 1]].copy() if cut_x else q          # swapping x/y mirrors: reverse order back

def connected_key(raw, key, screen, thr):
    """和螢幕亮色幕相連、色度高於 thr 的範圍（模糊或暗部仍屬於螢幕的綠）。"""
    lab = memo(raw, ('kcc', key, float(thr)), lambda: cv.connectedComponents((sig(raw, key) > thr).astype(np.uint8))[1])
    keep = np.unique(lab[screen & (lab > 0)])
    return pick(lab, keep[keep > 0])

def edge_despill(raw, out, key, q):
    """輸出收尾：四角框外、和螢幕相連的淡色幕殘邊（反光染色、模糊）去溢色。框外沒有 UI，只動到原片層；驗收已在之前做完。"""
    h, w = raw.shape[:2]
    # Everything it can touch lies within 8 px of the quad: work on that box only (connectivity stays full-frame).
    x0, y0 = np.maximum(np.floor(q.min(0)).astype(int)-30, 0); x1, y1 = np.minimum(np.ceil(q.max(0)).astype(int)+31, [w, h])
    if x1 <= x0 or y1 <= y0: return out
    box = (slice(y0, y1), slice(x0, x1))
    quad = np.zeros((y1-y0, x1-x0), np.uint8); cv.fillConvexPoly(quad, np.rint(q-[x0, y0]).astype(np.int32), 1)
    # Only a 6 px ring hugging the quad, in absolute pixels (a relative margin grows with a big phone and reached
    # shot 12's green folder, turning it blue-grey): glare-tinted residue sits on the screen edge / bezel.
    near = cv.dilate(quad, cv.getStructuringElement(cv.MORPH_ELLIPSE, (13, 13)))
    screen, _, _, _ = screen_blob(raw, key, q)
    ring = connected_key(raw, key, screen, 25)[box] & (near > 0)
    # Residue hugs the phone; a prop does not end there. Outside the quad, key pieces that reach past the ring
    # (or the box edge) are a prop behind a thin bezel (old12 frame 8: the folder touched the top edge).
    n, lab = cv.connectedComponents(((sig(raw, key)[box] > 25) & (quad == 0)).astype(np.uint8))
    far = cv.dilate(near, np.ones((19, 19), np.uint8)) == 0
    far[[0, -1], :] = True; far[:, [0, -1]] = True
    prop = np.unique(lab[far & (lab > 0)])
    is_prop = pick(lab, prop[prop > 0])
    region = (cv.dilate((ring & ~is_prop).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & ~is_prop
    untouched = np.abs(out[box].astype(np.int16)-raw[box]).max(2) <= 2      # blend already handled what it painted
    o = out.copy(); o[box] = despill(out[box], key, region & (quad == 0) & untouched)
    return o

def hand_despill(raw, out, key, q):
    """暗場收尾：螢幕的綠（藍）光照在握手機的手上，換成 UI 後就不該再有。只在手機周圍比螢幕暗很多時做
    （亮場的手受環境光照，溢色看不出來；亮場手機旁邊的綠色植物、道具也不能動，b2_16）。"""
    h, w = raw.shape[:2]; c = q.mean(0)
    short = min(np.linalg.norm(q[(k+1) % 4]-q[k]) for k in range(4)); r = int(.2*short)
    x0, y0 = np.maximum(np.floor(q.min(0)).astype(int)-r, 0); x1, y1 = np.minimum(np.ceil(q.max(0)).astype(int)+r+1, [w, h])
    if x1 <= x0 or y1 <= y0 or r < 4: return out
    box = (slice(y0, y1), slice(x0, x1)); quad = np.zeros((y1-y0, x1-x0), np.uint8)
    cv.fillConvexPoly(quad, np.rint(q-[x0, y0]).astype(np.int32), 1)
    d = cv.distanceTransform((quad == 0).astype(np.uint8), cv.DIST_L2, 3)
    band = (quad == 0) & (d < r); f = raw[box]; lum = cv.cvtColor(f, cv.COLOR_BGR2GRAY).astype(np.float32)
    scr = (sig(raw, key)[box] > S(raw, key)) & (quad > 0)
    lum_scr = float(np.median(lum[scr]))
    # dark around the phone (new27 24, new24 9, b2_14 5 against a screen at 88-140; old06 114 vs 76, b2_16 102 vs 94)
    if not scr.any() or not band.any() or np.median(lum[band]) > .4*lum_scr: return out
    # In dark scenes, saturated key glow on the hand right outside the bezel (b2_14 left thumb) can exceed L(raw, key)
    # while remaining much darker than the screen itself; allow despill on dark pixels in band too.
    wgt = np.clip(2-d/(.1*short), 0, 1)*band*((sig(raw, key)[box] < L(raw, key)) | (lum < .65*lum_scr))   # full up to 10 %, gone at 20 % of the short side
    wgt *= np.abs(out[box].astype(np.int16)-f).max(2) <= 2                        # only plate the UI did not paint
    o = out.copy(); x = out[box].astype(np.float32); kc = 1 if key == 'green' else 0; oc = [k for k in range(3) if k != kc]
    cap = (x[..., oc[0]]+x[..., oc[1]])/2
    x[..., kc] -= wgt*np.maximum(x[..., kc]-cap, 0)
    o[box] = np.clip(x, 0, 255).astype(np.uint8)
    return o

def align(q, ref):
    """把四角的順序轉到最接近參考四角的那一種（手機轉動時偵測結果的「左上」會換角）。"""
    return min((np.roll(q, k, 0) for k in range(4)), key=lambda x: float(np.abs(x-ref).sum()))

IMAGE_EXT = {'.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tif', '.tiff'}

def ui_index(i, fps, ufps, n, start=0., end='hold'):
    """原片第 i 格用 UI 影片的第幾格：依時間同步，原片第 start 秒時 UI 從第 0 格開始（之前停在第 0 格）；
    UI 播完後 hold＝停在最後一格、loop＝從頭重播。"""
    k = max(int((i/fps-start)*ufps+1e-6), 0)
    return k % n if end == 'loop' else min(k, n-1)

def load_ui(path, N, fps, long_side, start=0., end='hold', lang=None):
    """UI 圖 → 每格同一張；UI 影片 → 每格取同一時間的那一格（相同的格共用陣列）。回傳 (每格的 UI, 給報告的同步說明)。
    lang：同步說明的語言 'zh'／'en'；省略則依系統語言（report_lang.detect）。
    影片格縮到長邊不超過原片長邊：成品裡的螢幕不會比原片大，記憶體也和原片差不多。讀不到回傳 (None, None)。"""
    if path.suffix.lower() in IMAGE_EXT:
        ui = cv.imdecode(np.fromfile(path, np.uint8), cv.IMREAD_COLOR)
        return (None, None) if ui is None else ([ui]*N, None)
    cap = cv.VideoCapture(str(path)); ufps = cap.get(cv.CAP_PROP_FPS); n = 0
    while cap.grab(): n += 1
    cap.release()
    if n == 0 or ufps <= 0: return None, None
    idx = [ui_index(i, fps, ufps, n, start, end) for i in range(N)]
    need = set(idx); got = {}; cap = cv.VideoCapture(str(path))
    for k in range(max(need)+1):
        if not cap.grab(): break
        if k in need:
            ok, f = cap.retrieve()
            if ok:
                r = long_side/max(f.shape[:2])
                got[k] = cv.resize(f, None, fx=r, fy=r, interpolation=cv.INTER_AREA) if r < 1 else f
    cap.release()
    if not got: return None, None
    have = sorted(got)
    U = [got[k] if k in got else got[max([g for g in have if g <= k] or have[:1])] for k in idx]
    dur, udur = N/fps, n/ufps; end_at = start+udur
    zh = (lang or report_lang.detect()) == 'zh'
    if zh:
        note = [f'UI 是影片（{udur:.1f} 秒、{ufps:g} fps），已依時間和原片（{dur:.1f} 秒、{fps:g} fps）同步：UI 從原片第 {start:g} 秒開始播']
        if start > 0: note.append(f'原片前 {start:g} 秒先停在 UI 第一格')
        if start < 0: note.append(f'UI 前 {-start:g} 秒跳過')
        if end_at < dur: note.append(f'原片最後 {dur-end_at:.1f} 秒' + ('從頭重播 UI' if end == 'loop' else '停在 UI 最後一格'))
        if end_at > dur: note.append(f'UI 最後 {end_at-dur:.1f} 秒用不到')
        return U, '，'.join(note)+'。要換起點加 `--ui-start 秒數`（可為負，表示跳過 UI 開頭），要重播加 `--ui-end loop`。'
    note = [f'The UI is a video ({udur:.1f} s, {ufps:g} fps), synced to the plate ({dur:.1f} s, {fps:g} fps) by time: the UI starts {start:g} s into the plate']
    if start > 0: note.append(f'the plate holds the first UI frame for its first {start:g} s')
    if start < 0: note.append(f'the first {-start:g} s of the UI are skipped')
    if end_at < dur: note.append(f'for the last {dur-end_at:.1f} s of the plate the UI ' + ('loops from the start' if end == 'loop' else 'holds its last frame'))
    if end_at > dur: note.append(f'the last {end_at-dur:.1f} s of the UI go unused')
    return U, '; '.join(note)+'. To change where the UI starts, add `--ui-start SECONDS` (negative skips the start of the UI); to loop it, add `--ui-end loop`.'

def orient(q, ui):
    """UI 與螢幕長邊方向不同（直式 UI、手機橫拿）時把 UI 轉 90°：預設手機頂端朝左（逆時針轉）。"""
    portrait_ui = ui.shape[0] >= ui.shape[1]
    return np.roll(q, 1, 0) if (aspect(q) >= 1) != portrait_ui else q

def camera_end(f, q, key, ui):
    """手機頂端在哪一端：前鏡頭的挖孔、膠囊或瀏海（螢幕內、在一條短邊的中央、比螢幕暗、不是皮膚的小塊）。
    +1 = 在 UI 頂端那側（orient 的預設對了），-1 = 在對面，0 = 找不到或兩端都有。"""
    if ui.shape[0] < ui.shape[1]: q = np.roll(q, 1, 0)   # landscape UI: orient puts the phone's top on the UI's left
    W = 240; H = int(W*max(aspect(q), .3))
    x = cv.warpPerspective(f, cv.getPerspectiveTransform(np.float32(q), np.float32([[0, 0], [W, 0], [W, H], [0, H]])), (W, H), flags=cv.INTER_AREA)
    s = _sig(x, key); lum = cv.cvtColor(x, cv.COLOR_BGR2GRAY).astype(np.float32); scr = s > 40
    if scr.sum() < .3*W*H: return 0
    hole = (lum < .5*float(np.median(lum[scr]))) & (s < 20) & ~skin_mask(x)
    n, _, st, cen = cv.connectedComponentsWithStats(hole.astype(np.uint8)); ends = set()
    for j in range(1, n):
        x0, y0, bw, bh, a = st[j]
        # small, compact, centred on a short edge and clear of the sides (bezel corners, fingers from the side)
        if 3 <= a <= .01*W*H and bw <= .45*W and bh <= .12*H and x0 > 1 and x0+bw < W-1 and .3*W < cen[j][0] < .7*W and a >= .45*bw*bh:
            if cen[j][1] < .1*H: ends.add(1)
            elif cen[j][1] > .9*H: ends.add(-1)
    return ends.pop() if len(ends) == 1 else 0

def gray(f):
    return memo(f, 'gray', lambda: cv.cvtColor(f, cv.COLOR_BGR2GRAY).astype(np.float32))

def edge_points(f, q, key, n=40, rad=40, wide=.3):
    """四條邊各取 n 點（避開圓角），沿內法線找色幕→黑邊框的真實交界：外側要比螢幕暗（排除手指、反光），
    內側要一直是色幕。回傳每邊 (t, 位移 px)，只含有效點；位移 > 0 表示真實邊在四角邊的內側。
    一條邊在 ±rad 內不到 16 點時，再找一次，範圍是 ±max(100 px, wide × 這條邊到對邊的距離)：v0.9 只找 ±40 px，邊偏 >32 px 就一點都找不到，被當成
    「被擋住」而放行（old03 54–61 上下邊偏 47–59 px、new14 右邊偏 45–49 px、old06 130、old09 87；old03 38–49 偏約 100 px，
    固定 ±100 也看不到，所以範圍跟著螢幕大小走）。
    放寬後的點要 ≥16 且成一直線才採用：手指邊緣不是直線（new07 的指緣曾量成 41–70 px）。"""
    s = sig(f, key).astype(np.float32); lum = gray(f)
    c = q.mean(0); ts = np.linspace(.12, .88, n); out = []
    for k in range(4):
        a, b = q[k], q[(k+1) % 4]; d = (b-a)/max(float(np.linalg.norm(b-a)), 1e-6); nv = np.array([-d[1], d[0]])
        if np.dot(c-a, nv) < 0: nv = -nv
        t, o = _crossings(s, lum, a, b, nv, ts, rad)
        if len(t) < 16:
            span = abs(float(np.dot(q[(k+2) % 4]-a, nv))+float(np.dot(q[(k+3) % 4]-a, nv)))/2   # to the opposite side
            t2, o2 = _crossings(s, lum, a, b, nv, ts, int(max(100, wide*span)))
            p = _side_fit(t2, o2) if len(t2) >= 16 else None
            if p is not None and (np.abs(p[0]+p[1]*t2-o2) < 2).sum() >= max(16, .75*len(t2)): t, o = t2, o2
        out.append((t, o))
    return out

def _crossings(s, lum, a, b, nv, ts, rad):
    """edge_points 的一條邊：每個取樣點沿內法線 ±rad 找交界。畫面外的取樣無效，但只要交界前後 10 px 都在畫面內就算
    （v0.9 整條剖面碰到畫面邊就丟掉，靠近畫面邊的螢幕邊因此量不到）。"""
    T = np.linspace(-rad, rad, 8*rad+1); P = a[None]+(b-a)[None]*ts[:, None]
    X = (P[:, None, 0]+T[None]*nv[0]).astype(np.float32); Y = (P[:, None, 1]+T[None]*nv[1]).astype(np.float32)
    ps = cv.remap(s, X, Y, cv.INTER_LINEAR, borderValue=-999); pl = cv.remap(lum, X, Y, cv.INTER_LINEAR, borderValue=-999)
    tt, oo = [], []
    for t, sr, lr in zip(ts, ps, pl):
        v = sr > -900
        if v.sum() < 96: continue
        hi = float(np.percentile(sr[v], 90))
        if hi < 40: continue
        thr = hi/2; j = np.nonzero((sr[:-1] < thr) & (sr[1:] >= thr))[0]
        j = [x for x in j if 12 <= x < len(T)-30 and v[x-12:x+28].all()]
        if not j: continue
        j = min(j, key=lambda x: abs(T[x]))
        if np.median(sr[j+8:j+28]) < .7*hi: continue
        if lr[j-12:j-3].mean() > .8*lr[j+4:j+14].mean(): continue
        tt.append(t); oo.append(T[j]+(thr-sr[j])/max(sr[j+1]-sr[j], 1e-6)*(T[1]-T[0]))
    return np.array(tt), np.array(oo)

def _side_fit(t, o, inliers=False):
    """位移沿邊的直線 o = p0 + p1·t，重複去掉離群點（手指、陰影旁的假交界）再擬合；點太少回 None。
    點只集中在不到半條邊（其餘被手指擋住）時斜率不可靠，外推會放大成好幾 px：只量平移，斜率當 0。
    inliers=True 時另外回傳採用的點（edge_fit 只在這些點的範圍內量偏差）。"""
    if len(t) < 12: return None
    m = np.ones(len(t), bool)
    for _ in range(4):
        tt, oo = t[m], o[m]
        p = np.array([float(np.median(oo)), 0.]) if tt.max()-tt.min() < .38 else np.polyfit(tt, oo, 1)[::-1]
        r = np.abs(p[0]+p[1]*t-o); m2 = r < max(1., 2.5*float(np.median(r[m])))
        if m2.sum() < 10 or (m2 == m).all(): break
        m = m2
    return (p, m) if inliers else p

def edge_fit(f, q, key):
    """(看得到的那段邊偏離真實螢幕邊的最大值 px, 看得到的邊數)；沒有看得到的邊回 (0, 0)。
    只在採用的點的範圍內量，被擋住的那段不外推（new02 90：看得到的那段貼在 1.3 px 內，外推到被拇指擋住的那端成了
    3.4 px，整格黑掉；UI 在被擋住的地方蓋在手指底下，偏一點看不到）。"""
    dev = 0.; n = 0
    for t, o in edge_points(f, q, key):
        r = _side_fit(t, o, True)
        if r is None: continue
        p, m = r; e = t[m]
        if len(t) >= 16:
            dev = max(dev, abs(p[0]+e.min()*p[1]), abs(p[0]+e.max()*p[1])); n += 1
    return dev, n

def snap(f, q, key):
    """把四角的每條邊吸附到真實螢幕邊（看得到 ≥ 40% 的邊才動），四角取相鄰兩邊的交點；不合理就回原四角。
    取樣位置跟著四角走，四角偏很多時一次吸附會殘留 1–2 px，所以重複到收斂（最多 3 次）。"""
    q0 = np.float32(q)
    for _ in range(3):
        q1 = _snap_once(f, q0, key)
        if np.abs(q1-q0).max() < .2: return q1
        q0 = q1
    return q0

def _snap_once(f, q, key):
    q = np.asarray(q, np.float64); c = q.mean(0); lines = []
    for k, (t, o) in enumerate(edge_points(f, q, key)):
        a, b = q[k], q[(k+1) % 4]; d = (b-a)/max(float(np.linalg.norm(b-a)), 1e-6); nv = np.array([-d[1], d[0]])
        if np.dot(c-a, nv) < 0: nv = -nv
        p = _side_fit(t, o) if len(t) >= 16 else None
        lines.append((a, b) if p is None else (a+nv*p[0], b+nv*(p[0]+p[1])))
    def cross(l1, l2):
        (p1, p2), (p3, p4) = l1, l2; d1, d2 = p2-p1, p4-p3; den = d1[0]*d2[1]-d1[1]*d2[0]
        if abs(den) < 1e-9: return None
        u = ((p3[0]-p1[0])*d2[1]-(p3[1]-p1[1])*d2[0])/den; return p1+u*d1
    qs = [cross(lines[k-1], lines[k]) for k in range(4)]
    if any(x is None for x in qs): return q.astype(np.float32)
    qs = np.float32(qs)
    if not cv.isContourConvex(qs) or np.abs(qs-q).max() > 100 or not .8 < cv.contourArea(qs)/max(cv.contourArea(np.float32(q)), 1) < 1.25:
        return q.astype(np.float32)
    return qs

def edge_gap(f, q, key):
    """四角每條邊到原片色幕真實邊緣的距離（沿內法線，px；被遮住或不是乾淨邊緣的邊回 nan）。
    沿邊中段取 25 點，在色度上找訊號過半處（次像素）。逐格變化大 = UI 在螢幕裡滑動（v0.4 的時間平滑就是這樣，
    邊緣有色幕遮罩蓋著，其他驗收都看不出來）。"""
    s = sig(f, key).astype(np.float32); c = q.mean(0); out = np.full(4, np.nan)
    T = np.linspace(-15, 15, 121); ts = np.linspace(.25, .75, 25)
    for k in range(4):
        a, b = q[k], q[(k+1) % 4]; d = (b-a)/max(float(np.linalg.norm(b-a)), 1e-6); n = np.array([-d[1], d[0]])
        if np.dot(c-a, n) < 0: n = -n
        P = a[None]+(b-a)[None]*ts[:, None]
        prof = cv.remap(s, (P[:, None, 0]+T[None]*n[0]).astype(np.float32), (P[:, None, 1]+T[None]*n[1]).astype(np.float32),
                        cv.INTER_LINEAR, borderValue=-999)
        offs = []
        for pr in prof:
            lo, hi = np.median(pr[:20]), np.median(pr[-20:])
            if hi < 80 or lo > 20 or (pr < -900).any(): continue
            thr = (lo+hi)/2; j = np.nonzero((pr[:-1] < thr) & (pr[1:] >= thr))[0]
            if len(j) != 1: continue
            j = j[0]; offs.append(T[j]+(thr-pr[j])/(pr[j+1]-pr[j])*(T[1]-T[0]))
        if len(offs) >= 8: out[k] = np.median(offs)
    return out

def rank(m):
    return (m['ok'], m['shape'], m['fit'], -(m['leak']+m.get('tint', 0)+m['over']+m['stray']+.01*m.get('edge', 0)))

def matte(raw, key, q=None):
    """只消色：把螢幕的色幕壓成暗色，不貼 UI（翻面、甩動模糊、進出畫面時的最後手段）。"""
    s = sig(raw, key).astype(np.float32)
    strong = (s > S(raw, key)).astype(np.uint8)
    _, lab = cv.connectedComponents(cv.dilate(((s > 25) | (strong > 0)).astype(np.uint8), np.ones((7, 7), np.uint8)))
    keep = np.unique(lab[strong > 0]); keep = keep[keep > 0]     # incl. blur fringe connected to the bright screen
    if q is not None:   # only the blob(s) touching the phone, if we know roughly where it is
        h, w = raw.shape[:2]; c = q.mean(0); near = np.zeros((h, w), np.uint8)
        cv.fillConvexPoly(near, np.rint(c+(q-c)*1.6).astype(np.int32), 1)
        keep = np.intersect1d(keep, np.unique(lab[near > 0]))
    region = cv.dilate(pick(lab, keep).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    a = np.clip((s-10)/50, 0, 1)*region
    a = cv.GaussianBlur(a, (0, 0), .8)[..., None]
    return despill((raw*(1-a)+np.float32([22, 22, 24])*a).astype(np.uint8), key, region)

def despill(img, key, region):
    """標準去溢色（平均法）：區域內把綠（或藍）通道壓到不超過另兩個通道的平均，膚色邊緣不會變黃。"""
    o = img.copy(); c = 1 if key == 'green' else 0; others = [x for x in range(3) if x != c]
    cap = ((o[..., others[0]].astype(np.uint16)+o[..., others[1]])//2).astype(np.uint8)
    o[..., c] = np.where(region, np.minimum(o[..., c], cap), o[..., c])
    return o

DOC_EN = """One-step phone screen composite + automatic QA + round-by-round fixes.

First round: python scripts/auto.py --plate plate.mp4 --ui screen.png --out-dir v1
Next round:  python scripts/auto.py --plate plate.mp4 --ui screen.png --out-dir v2 --prev v1 --seeds 8,60
Every round writes report.md (Chinese on a Chinese system, English otherwise; ends with the suggested next command)
and review.mp4 (plate on the left, result on the right).
With --prev, each frame keeps whichever version passed QA better, so a round never gets worse than the last
(by the automatic QA measures).
"""

def main():
    # --help 和錯誤訊息也依系統語言：先單獨讀 --lang，再建完整的參數說明
    pre = argparse.ArgumentParser(add_help=False); pre.add_argument('--lang', choices=report_lang.CHOICES, default='auto')
    lang = report_lang.detect(pre.parse_known_args()[0].lang)   # 'zh' 或 'en'：report.md、同步說明、--help、錯誤訊息
    L = lambda c, e: c if lang == 'zh' else e
    p = argparse.ArgumentParser(description=L(__doc__, DOC_EN), formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--plate', type=Path, required=True, help=L('未貼 UI 的原片', 'the plate (the clip before the UI is composited)'))
    p.add_argument('--ui', type=Path, required=True, help=L('要貼上的 UI：圖（PNG/JPG）或影片（依時間和原片同步）',
                                                            'the UI to composite: an image (PNG/JPG) or a video (synced to the plate by time)'))
    p.add_argument('--out-dir', type=Path, required=True, help=L('新的輸出資料夾（不可已存在）', 'a new output folder (must not exist yet)'))
    p.add_argument('--key', choices=['green', 'blue'], help=L('原片色幕顏色；省略則自動判斷', 'screen key colour of the plate; detected automatically if omitted'))
    p.add_argument('--seeds', help=L('指定種子幀，逗號分隔（從 0 算），例如 8,60', 'seed frames, comma separated and counted from 0, e.g. 8,60'))
    p.add_argument('--prev', type=Path, help=L('上一輪輸出資料夾：逐格保留較好的版本', "the previous round's output folder: keeps the better version frame by frame"))
    p.add_argument('--ui-turn', type=int, choices=[0, 90, 180, 270], default=0, help=L('UI 方向不對時再轉幾度（逆時針）',
                                                                                       'extra rotation in degrees, counter-clockwise, when the UI faces the wrong way'))
    p.add_argument('--ui-start', type=float, default=0., help=L('UI 影片從原片第幾秒開始播（預設 0；負數＝跳過 UI 開頭幾秒）',
                                                                'second of the plate at which a UI video starts (default 0; negative skips the start of the UI)'))
    p.add_argument('--ui-end', choices=['hold', 'loop'], default='hold', help=L('UI 影片比原片短時：hold＝停在最後一格（預設）、loop＝重播',
                                                                                'when a UI video is shorter than the plate: hold = keep its last frame (default), loop = play it again'))
    p.add_argument('--lang', choices=report_lang.CHOICES, default='auto',
                   help=L('report.md、--help 和錯誤訊息的語言（選用）：auto＝依系統語言（預設；中文系統用中文，其他一律英文）、zh、en；也可用環境變數 CLIPUI_LANG',
                          'language of report.md, --help and error messages (optional): auto = follow the system language '
                          '(default; Chinese on a Chinese system, English otherwise), zh, en; or set CLIPUI_LANG'))
    a = p.parse_args()
    if a.out_dir.exists(): p.error(L('輸出資料夾已存在，請換一個新名字（舊版本會保留）', 'the output folder already exists; pick a new name (earlier versions are kept)'))
    cap = cv.VideoCapture(str(a.plate)); fps = cap.get(cv.CAP_PROP_FPS); F = []
    while True:
        ok, f = cap.read()
        if not ok: break
        F.append(f)
    cap.release()
    if not F or fps <= 0: p.error(L(f'讀不到影片：{a.plate}（中文路徑讀不到時，先複製到英數路徑）',
                                          f'cannot read the video: {a.plate} (if the path has non-ASCII characters, copy it to a plain ASCII path first)'))
    h, w = F[0].shape[:2]; N = len(F)
    U, ui_note = load_ui(a.ui, N, fps, max(h, w), a.ui_start, a.ui_end, lang)   # U[i]＝第 i 格要貼的 UI
    if U is None: p.error(L(f'讀不到 UI：{a.ui}（圖用 PNG/JPG；影片的中文路徑讀不到時，先複製到英數路徑）',
                                  f'cannot read the UI: {a.ui} (use PNG/JPG for images; if a video path has non-ASCII characters, copy it to a plain ASCII path first)'))
    ui = U[0]                                         # 方向判斷只看長寬（影片每格同尺寸）
    # Candidates are judged with a plain grey stand-in UI, so a UI that itself contains green (or blue) is never
    # mistaken for leaking key; the real UI is only used for the final render.
    qui = np.broadcast_to(np.uint8(128), ui.shape)   # one colour: warp_ui skips the warp (it would stay grey)
    sample = F[::max(1, N//12)]
    key = a.key or max(['green', 'blue'], key=lambda k: sum(int((sig(f, k) > 45).sum()) for f in sample))

    # 1. 每格看得到多少色幕 → 看不到的段落不貼 UI
    area = np.array([int((sig(f, key) > S(f, key)).sum()) for f in F])
    full = [i for i in range(0, N, 2) if (r := screen_quad(F[i], key))]
    ref_area = float(np.median(area[full])) if full else float(area.max())
    if ref_area < .01*h*w: p.error(L(f'整支影片找不到{"綠" if key == "green" else "藍"}幕，請確認 --key', f'no {key} screen found anywhere in the clip; check --key'))
    visible = area > .05*ref_area

    # 2. 種子幀：使用者指定 + 每個可見段自動挑一格最完整的
    seeds_q = {}
    for s in [int(x) for x in a.seeds.split(',')] if a.seeds else []:
        if not 0 <= s < N: p.error(L(f'種子幀 {s} 超出範圍 0–{N-1}', f'seed frame {s} is out of range 0–{N-1}'))
        r = screen_quad(F[s], key)
        if not r: p.error(L(f'第 {s} 格看不到完整的螢幕（被遮住、出框或反光），換一格試試',
                                     f'frame {s} does not show the whole screen (covered, out of frame or washed out by glare); try another frame'))
        rw = screen_quad(F[s], key, washed=True)
        seeds_q[s] = orient((rw if rw and rw[1] > 1.15*r[1] else r)[0], ui)   # b3_03: half washed white
    turned = set()
    status = ['hold']*N; quads = [None]*N; lost = []; no_seed = []
    for sa, sb in runs([i for i in range(N) if visible[i]]):
        mine = [s for s in seeds_q if sa <= s <= sb]
        if not mine:
            cand = [(r[1], i) for i in range(sa, sb+1, 2) if (r := screen_quad(F[i], key))]
            if not cand: no_seed.append((sa, sb)); continue
            best = max(cand)[1]; r = screen_quad(F[best], key); rw = screen_quad(F[best], key, washed=True)
            seeds_q[best] = orient((rw if rw and rw[1] > 1.15*r[1] else r)[0], ui); mine = [best]   # b3_03: half washed white
        # The end with the front camera is the phone's top; without one, orient's default stands (v0.12 review: b2_18
        # lying flat had the UI upside down for the whole shot, the camera hole at the other end). Per seed, like orient.
        for s in mine:
            seeds_q[s] = np.roll(seeds_q[s], (2 if camera_end(F[s], seeds_q[s], key, ui) < 0 else 0)+a.ui_turn//90, 0); turned.add(s)
        try:
            qs, l = track_segment(F, sa, sb, {s: seeds_q[s] for s in mine}, key)
        except ValueError:
            no_seed.append((sa, sb)); continue
        lost += l
        for i, q in qs.items(): quads[i] = q; status[i] = 'tracked'
    for sa, sb in no_seed:
        for i in range(sa, sb+1): status[i] = 'manual-review / no complete screen'
    for s in set(seeds_q)-turned: seeds_q[s] = np.roll(seeds_q[s], a.ui_turn//90, 0)

    # 3. 每格從候選四角裡選第一個通過驗收的：這一輪追蹤 → 上一輪 → 直接偵測 → 由前後已通過的格外推。
    #    全部不過的格子只消色（壓暗色幕、不貼 UI），報告另外列出，不算成「貼好了」。
    prev = None
    if a.prev:
        prev = json.loads((a.prev/'track.json').read_text(encoding='utf-8'))
        prev['source'] = json.loads((a.prev/'qa.json').read_text(encoding='utf-8'))['source']   # 連同反光／去溢色等畫法一起沿用
        if len(prev['screen_quads']) != N or prev.get('key') != key: p.error(L('--prev 的影片長度或色幕顏色和這次不同', '--prev has a different clip length or key colour from this run'))
    ref_q = (float(np.median([cv.contourArea(q) for q in seeds_q.values()])) if seeds_q else .1*h*w,
             float(np.median([aspect(q) for q in seeds_q.values()])) if seeds_q else 1.,
             np.median([angles(q) for q in seeds_q.values()], axis=0) if seeds_q else None)
    if prev and prev.get('ref_q'):   # 各輪用同一把尺：加進來的種子幀（常在反光段）不改變參考形狀
        r = prev['ref_q']; ref_q = (r[0], r[1], np.float64(r[2]) if r[2] is not None else None)
    best = [None]*N                                   # (驗收, None, 四角, 來源)；成品不留（每格約 3 MB，輸出時本來就重畫）
    tried = [[] for _ in range(N)]                    # 每格試過的 (四角, 來源)，反光處理會逐一再試
    glared = [0]*N                                    # tried[i][:glared[i]] 已做過反光處理（跨輪不重做）
    for i in range(N):                                # 只露出一小角的格子也試著由相鄰格對齊
        if status[i] == 'hold' and area[i] > .002*h*w: status[i] = 'partial'
    ok = lambda i: best[i] is not None and best[i][0]['ok']
    def render(i, q, src, final=False):
        """同一個來源標記 src 一定畫出同一張圖：驗收（灰 UI）和輸出（真 UI）只差 UI 本身與 final 的原片層去溢色。"""
        u = U[i] if final else qui
        zone = cv.dilate((sig(F[i], key) > L(F[i], key)).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0 if 'despill' in src else None
        return glare_render(F[i], u, q, key, final, zone) if 'glare' in src else blend(F[i], u, q, key, final, zone)
    flags = lambda src: ''.join('+'+t for t in ('glare', 'fast', 'despill') if t in src)   # 換來源時保留畫法與驗收方式
    ex = ThreadPoolExecutor(THREADS)                  # 逐格獨立的段落並行（OpenCV／NumPy 會放開 GIL）
    pmap = lambda fn, idx: list(ex.map(fn, idx))
    first_pass = [False]
    def consider(i, q, src):
        q = np.float32(q)
        # 初始評估時鄰格只有前面的處理過（和依序執行時一樣），之後前後都看
        near = (i-1, i-2) if first_pass[0] else (i-1, i+1, i-2, i+2)
        near_ok = [best[k][2] for k in near if 0 <= k < N and best[k] is not None and best[k][0]['ok']]
        # Prefer verified neighbouring quads over raw unverified tracker quads (prevents scrambled tracker quads on
        # cropped/rotating shots like b2_18 f87-96 from permuting clean interpolated corners).
        ref = near_ok[0] if near_ok else quads[i]
        if ref is not None and q.shape == (4, 2): q = align(q, ref)
        if q.shape != (4, 2) or not np.isfinite(q).all() or not cv.isContourConvex(q): return
        # 每個候選先吸附到真實螢幕邊再驗收，原四角留作備案
        qs = snap(F[i], q, key)
        for cq in ((qs, q) if np.abs(qs-q).max() > .3 else (q,)):
            if ok(i): return
            if any(np.abs(cq-t).max() < 1.5 and flags(s) == flags(src) for t, s in tried[i]): continue   # same quad and render already judged
            tried[i].append((cq, src))
            o = render(i, cq, src); cand = (qa(F[i], o, cq, key, ref_q, glare='glare' in src, fast='fast' in src), None, cq, src)
            if best[i] is None or rank(cand[0]) > rank(best[i][0]): best[i] = cand
    def initial(i):
        if status[i] == 'hold': return
        if quads[i] is not None: consider(i, quads[i], 'new')
        if prev and prev['status'][i] == 'tracked' and not ok(i): consider(i, prev['screen_quads'][i], 'prev'+flags(prev['source'][i]))
        # 偵測到的四角先貼齊螢幕邊（plane_lock 沿四邊擬合直線）再驗收：輪廓近似的四角在圓角處差好幾 px，
        # 而且逐格各自量，直接用會讓 UI 在螢幕裡亂跳（舊 06：邊距逐格差 2–9 px，貼齊後見測試記錄第 10 節）。
        if not ok(i) and (r := screen_quad(F[i], key)):
            consider(i, plane_lock([F[i]], [r[0]], key)[0][0], 'detect')
            if not ok(i): consider(i, r[0], 'detect')
        # 低門檻：模糊邊；merge：反光切開的碎塊；washed：連反光沖淡的淡色幕一起
        for thr, merge, washed in ((None, False, False), (.6*S(F[i], key), False, False), (None, True, False), (None, True, True)):
            if not ok(i) and (r := screen_quad(F[i], key, allow_border=True, thr=thr, merge=merge, washed=washed)):
                consider(i, plane_lock([F[i]], [r[0]], key)[0][0], 'detect')
                if not ok(i): consider(i, r[0], 'detect')
        # phone larger than the picture: rebuild from the two visible side edges + the seed's aspect
        if not ok(i) and quads[i] is not None and (r := from_sides(F[i], key, ref_q[1], quads[i])) is not None:
            consider(i, r, 'detect')
    # 有追蹤結果的格子互不相關，並行；沒有的（要借前一兩格的四角對齊）再依序補跑，結果和全部依序執行相同。
    first_pass[0] = True
    pmap(initial, [i for i in range(N) if quads[i] is not None])
    for i in range(N):
        if quads[i] is None: initial(i)
    first_pass[0] = False
    # Speed from the tracker's smooth quads (independent of which candidate wins), never from chosen quads:
    # a popped quad must not be able to declare itself "fast" and waive its own check.
    speed = [np.abs(quads[i+1]-quads[i-1]).max()/2 if 0 < i < N-1 and quads[i-1] is not None and quads[i+1] is not None else 0.
             for i in range(N)]
    # 修補：外推 → 內插 → 快速甩動 → 反光 → 去溢色。新通過的格子會成為鄰格的依據，所以重複到沒有進展（最多 3 輪）。
    for _round in range(3):
        before = sum(ok(i) for i in range(N))
        for step in (1, -1):                              # 由已通過的前兩格等速外推，再貼邊微調
            for i in (range(N) if step == 1 else range(N-1, -1, -1)):
                j, k = i-step, i-2*step
                if status[i] == 'hold' or ok(i) or not (0 <= j < N and ok(j)): continue
                if not (0 <= k < N and ok(k)): k = j     # only one good neighbour: shift only (pred == q_j)
                pred = 2*best[j][2]-best[k][2]
                # 有定位標記時最準：由前一格（反向掃描時是後一格）的四角，照標記算出的透視帶過來
                if (mq := marker_step(F[j], F[i], best[j][2], key)) is not None: consider(i, mq, 'marker')
                if not ok(i): consider(i, pred, 'extrapolate')
                if not ok(i): consider(i, plane_lock([F[i]], [pred], key)[0][0], 'extrapolate')
                if not ok(i) and (sq := shift_to(F[i], F[j], best[j][2], key, pred)) is not None:
                    consider(i, sq, 'extrapolate')
                    if not ok(i): consider(i, plane_lock([F[i]], [sq], key)[0][0], 'extrapolate')
                # Screen cut by the picture on both ends of an axis (pushing in past the frame): chaining neighbours
                # shrinks the quad a little each frame. Re-anchor on the nearest frame where the whole screen showed.
                anc = min((k for k in full if ok(k)), key=lambda k: abs(k-i), default=None)
                if not ok(i) and anc is not None and anc != j and (sq := shift_to(F[i], F[anc], best[anc][2], key, pred)) is not None:
                    consider(i, sq, 'extrapolate')
                    if not ok(i): consider(i, plane_lock([F[i]], [sq], key)[0][0], 'extrapolate')
                if not ok(i) and (sq := from_sides(F[i], key, ref_q[1], pred)) is not None: consider(i, sq, 'extrapolate')
        i = 0                                             # 夾在兩格通過之間、最多 18 格的缺口：線性內插（每格仍要過驗收）
        while i < N:
            if ok(i) or status[i] == 'hold' or i == 0 or not ok(i-1): i += 1; continue
            j = i
            while j < N and not ok(j) and status[j] != 'hold' and j-i < 18: j += 1
            if j < N and ok(j):
                for k in range(i, j):
                    qk = best[i-1][2]+(best[j][2]-best[i-1][2])*(k-i+1)/(j-i+1)
                    consider(k, qk, 'interpolate')
                    if not ok(k): consider(k, plane_lock([F[k]], [qk], key, wide=True)[0][0], 'interpolate')   # 貼看得到的螢幕邊微調
            i = j+1
        # 下面三段每格只讀寫自己的 best[i]／tried[i]，並行。
        def fast(i):                                      # 快速甩動：動態模糊讓背景透進四角內，改用 fast 驗收
            if best[i] is None or ok(i) or status[i] == 'hold' or speed[i] <= 20: return
            m, _, q, src = best[i]; m2 = qa(F[i], render(i, q, src), q, key, ref_q, fast=True)
            if rank(m2) > rank(m): best[i] = (m2, None, q, src+'+fast')
        def glare(i):                                     # 位置對、只差反光：每組試過的四角都做一次反光處理
            if best[i] is None or ok(i): return
            todo = tried[i][glared[i]:]; glared[i] = len(tried[i])
            for q, src in todo:
                if ok(i): break
                o2 = render(i, q, src+'+glare'); m2 = qa(F[i], o2, q, key, ref_q, glare=True)
                if m2['shape'] and m2['fit'] and (m2['stray_in'] > STRAY_MAX or m2['washed'] > LEAK_MAX) and rank(m2) > rank(best[i][0]):
                    best[i] = (m2, None, q, src+'+glare')
        def despill_try(i):                               # 位置對、只剩模糊細邊殘綠：去溢色
            if best[i] is None or ok(i): return
            m, _, q, src = best[i]
            # Thin fringe only; or, under glare, only tinted screen (full-strength key fully covered).
            if m['shape'] and m['fit'] and m['over'] <= OVER_MAX and (m['core'] <= LEAK_MAX or ('glare' in src and m['leak_strong'] <= LEAK_MAX)):
                o2 = render(i, q, src+'+despill'); m2 = qa(F[i], o2, q, key, ref_q, glare='glare' in src, fast='fast' in src)
                if m2['ok']: best[i] = (m2, None, q, src+'+despill')
        for step in (fast, glare, despill_try): pmap(step, range(N))
        if sum(ok(i) for i in range(N)) == before: break

    # 不做時間平滑（v0.4–v0.6 有）：平滑把前後格的位置平均進來，手機加減速或移動快時四角就偏離真實螢幕，
    # UI 在螢幕裡滑動（新 01 邊距逐格變化 0.08 → 0.24 px；舊 06 偵測格平滑後偏 6–9 px，貼邊精修後只差 0.7 px 以內）。
    # 各來源的四角都已貼齊螢幕邊（追蹤器、偵測都經 plane_lock），切換來源的跳動交給下面的跳動檢查。
    # 跳動檢查：一格的四角偏離前後兩格平均太多（容許值隨追蹤速度放寬），先改用前後平均重試，仍不過就不算通過。
    #    每次先處理偏離最多的一格（真正跳掉的那格偏離最大，鄰格只受一半影響），處理完重算。
    pops = []; fixed = set()
    while True:
        # 至少 3 條邊確認貼在螢幕上的格子位置已經被證實，不做跳動檢查：原片裡手機本身一頓一頓地動時（AI 影片常見），
        # 和前後格差很多是對的（v0.9 前 39 支有 30 多格這種誤報，邊都貼在 0.4 px 內）。只檢查看不到邊、無法驗證的格子。
        dev = [(np.abs(best[i][2]-(best[i-1][2]+best[i+1][2])/2).max()-(12+.5*speed[i]), i)
               for i in range(1, N-1) if i not in fixed and ok(i-1) and ok(i) and ok(i+1) and best[i][0].get('edge_sides', 0) < 3]
        if not dev or max(dev)[0] <= 0: break
        i = max(dev)[1]; fixed.add(i); mid = ((best[i-1][2]+best[i+1][2])/2).astype(np.float32)
        src = best[i-1][3]
        for cand in (mid, plane_lock([F[i]], [mid], key, wide=True)[0][0].astype(np.float32)):
            o = render(i, cand, src); m = qa(F[i], o, cand, key, ref_q, glare='glare' in src, fast='fast' in src)
            if m['ok']: best[i] = (m, None, cand, 'interpolate'+flags(src)); break
        else:
            pops.append(i)   # every per-frame check passed; keep it, but list it for review instead of blacking it out
    # 短段跳動／偏移平台修復（1–6 格）：當追蹤器短暫飄移（例如 b2_08 f19-20、f80-83 即使 es=3 仍突然跳開 60-85 px 再跳回），
    # 單格 pops 抓不到多格平台；這裡偵測「整段偏離前後穩定格內插過大」的短段，並嘗試用平滑內插＋反光重建。
    for run_len in range(1, 7):
        ra = 1
        while ra + run_len < N:
            rb = ra + run_len - 1
            if ok(ra-1) and ok(rb+1) and all(ok(k) for k in range(ra, rb+1)):
                q_a, q_b = best[ra-1][2], best[rb+1][2]
                # Check if entry and exit jumps are both anomalously large compared to the smooth bridge q_a -> q_b
                step_bridge = np.abs(q_b - q_a).max() / (run_len + 1)
                j_in = np.abs(best[ra][2] - q_a).max()
                j_out = np.abs(q_b - best[rb][2]).max()
                thr_jump = max(28., 2.5 * step_bridge + 18.)
                if j_in > thr_jump and j_out > thr_jump:
                    rebuilt = {}
                    src_base = best[ra-1][3]
                    ok_all = True
                    for k in range(ra, rb+1):
                        qk = (q_a + (q_b - q_a) * (k - ra + 1) / (run_len + 1)).astype(np.float32)
                        cands = [qk, plane_lock([F[k]], [qk], key, wide=True)[0][0].astype(np.float32)]
                        got = None
                        for cq in cands:
                            if np.abs(cq - qk).max() > 25.: continue
                            for s_try in (src_base, src_base + ('+glare' if 'glare' not in src_base else ''), src_base + '+glare+despill'):
                                o = render(k, cq, s_try)
                                m = qa(F[k], o, cq, key, ref_q, glare='glare' in s_try, fast='fast' in s_try)
                                if m['ok']:
                                    got = (m, None, cq, 'interpolate' + flags(s_try))
                                    break
                            if got is not None: break
                        if got is None:
                            ok_all = False; break
                        rebuilt[k] = got
                    if ok_all:
                        for k, val in rebuilt.items():
                            best[k] = val
                        ra = rb + 1
                        continue
            ra += 1
    # 反光升級補完（放在跳動修復之後，讓內插補回的格子也能一併清除反光區標記與殘綠點）
    def glare_upgrade(i):
        if not ok(i) or 'glare' in best[i][3]: return
        m, _, q, src = best[i]
        # Only a screen really washed out by a reflection. Stray key at a finger's edge (stray_in) is not glare: upgrading on
        # it switched ~1,700 finger frames to the glare render and cut a hole in old07's motion-blurred finger (108-121).
        if m.get('washed', 0.) <= .008: return
        o2 = render(i, q, src + '+glare')
        m2 = qa(F[i], o2, q, key, ref_q, glare=True, fast='fast' in src)
        if m2['ok'] and m2['stray'] < m['stray'] - .001 and (m2['leak'] + m2['tint'] <= m['leak'] + m['tint'] + .001):
            best[i] = (m2, None, q, src + '+glare')
    pmap(glare_upgrade, range(N))
    source = ['plate']*N; metrics = [None]*N; final_bad = [False]*N
    # 盡力版：夾在通過格中間、最多 4 格的失敗段不壓黑。播放時單格黑閃比少許漏色、反光或 2–3 px 的貼邊誤差明顯得多
    # （v0.9 驗收：new02、new10、new23、old07、new26、old08）。用最接近通過的那一版（形狀、貼合、溢畫要過，且不能大幅偏離前後內插）；
    # 不夠格就用前後通過格的內插四角。照樣列為未通過。
    # A solid chunk of key colour showing is worse than the dark matte (v0.10 review, new20 60–62: 7–12 % left bright
    # green under the thumb; old07 142–145 at most 0.26 %). Judged per run: one bad frame turns the whole run back to
    # matte, or a lone UI frame flashes between dark ones (v0.11 review, new20 61 between 60 and 62; 49 beside 50).
    effort = {}
    for ra, rb in runs([i for i in range(N) if not ok(i) and status[i] != 'hold'], gap=1):
        if rb-ra >= 4 or ra == 0 or rb == N-1 or not (ok(ra-1) and ok(rb+1)): continue
        cand = {}
        for i in range(ra, rb+1):
            q_interp = (best[ra-1][2]+(best[rb+1][2]-best[ra-1][2])*(i-ra+1)/(rb-ra+2)).astype(np.float32)
            m = best[i][0] if best[i] is not None else None
            if m is not None and m['shape'] and m['fit'] and m['over'] <= OVER_MAX and np.abs(best[i][2]-q_interp).max() <= 30.:
                cand[i] = (best[i][2], best[i][3])
            else:
                cand[i] = (q_interp, 'interpolate'+flags(best[ra-1][3]))
        if all(qa(F[i], render(i, q, src), q, key, ref_q, glare='glare' in src, fast='fast' in src)['core'] <= EFFORT_CORE_MAX
               for i, (q, src) in cand.items()):
            effort.update(cand)
    ui_keyish = any(bool((_sig(u, key) > 25).any()) for u in {id(u): u for u in U}.values())
    def ui_key(i, q):
        """Where the real UI itself is key-coloured in frame i (None for a UI without key colour)."""
        if not ui_keyish: return None
        scr, (yy, xx) = pt.warp_ui(U[i], overfill(q), (w, h))
        m = np.zeros((h, w), bool); m[yy, xx] = cv.dilate((_sig(scr, key) > 25).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        return m
    def final(i):
        """第 i 格的成品（各格互不相關，多執行緒並行）。"""
        f = F[i]
        if ok(i):
            metrics[i], _, quads[i], source[i] = best[i]; status[i] = 'tracked'
            o = render(i, quads[i], source[i], final=True)   # 驗收用的是未去溢色版；輸出時才對原片層去溢色
            o = edge_despill(f, o, key, quads[i])
            # 最終成品複驗：用真 UI、原片層去溢色與框外收尾之後的實際像素再驗一次（UI 本身的綠／藍不算漏色）。
            m = qa(f, o, quads[i], key, ref_q, glare='glare' in source[i], fast='fast' in source[i], ignore=ui_key(i, quads[i]))
            if not m['ok']: final_bad[i] = True
            return hand_despill(f, o, key, quads[i])   # after the recheck: it only touches the plate's hands outside the quad
        if i in effort:
            q_e, src = effort[i]
            o = edge_despill(f, render(i, q_e, src, final=True), key, q_e)
            quads[i], source[i], status[i] = q_e, 'effort-'+src, 'best effort'
            metrics[i] = qa(f, o, q_e, key, ref_q, glare='glare' in src, fast='fast' in src, ignore=ui_key(i, q_e))
            return hand_despill(f, o, key, q_e)
        if best[i] is None and status[i] == 'hold':
            # The phone just entering or leaving (under 5 % of the screen showing): darken the sliver of key next to
            # where a neighbour within 3 frames has the phone, instead of leaving it bright (v0.11 review, new15 7-8).
            # Status stays 'hold': it is not a frame that lost its UI.
            k = min((k for k in range(max(i-3, 0), min(i+4, N)) if best[k] is not None), key=lambda k: abs(k-i), default=None)
            if k is not None and (sig(f, key) > S(f, key)).any():
                source[i] = 'matte'; return matte(f, key, best[k][2])
            return f
        if best[i] is not None or (sig(f, key) > S(f, key)).sum() > .002*h*w:
            q = best[i][2] if best[i] is not None else None
            o = matte(f, key, q); status[i] = 'matte only'; source[i] = 'matte'
            if q is not None: quads[i] = q
            near = cv.dilate((sig(f, key) > L(f, key)).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0   # incl. blur fringe
            metrics[i] = dict(leak=float(((_sig(o, key) > 25) & near).sum())/max(int(near.sum()), 1), leak_strong=0., core=0., cover=0., over=0., stray=0., stray_in=0., shape=True, fit=True, ok=False)
            return o
        return f
    a.out_dir.mkdir(parents=True)
    def frames_in_order():
        """Final frames in order, at most 2×THREADS in flight (ex.map would queue the whole shot at once)."""
        pend = deque()
        for i in range(N):
            pend.append(ex.submit(final, i))
            if len(pend) >= 2*THREADS: yield pend.popleft().result()
        while pend: yield pend.popleft().result()
    encode(a.plate, a.out_dir/'candidate.mp4', frames_in_order(), w, h, fps)
    ex.shutdown()
    matte_frames = [i for i in range(N) if status[i] == 'matte only']
    effort_frames = [i for i in range(N) if status[i] == 'best effort']
    final_bad = [i for i in range(N) if final_bad[i]]
    rejected = {i: dict(best[i][0], source=best[i][3]) for i in matte_frames+effort_frames if best[i] is not None}   # 最接近通過的候選
    del best

    # 4. 產物：track.json（可接 phone_ui.py run --track）、qa.json、reference.png、review.mp4、report.md
    fill = next((q for q in quads if q is not None), np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]))
    sq = []
    for q in quads:
        fill = q if q is not None else fill; sq.append(np.asarray(fill).tolist())
    (a.out_dir/'track.json').write_text(json.dumps(dict(fps=fps, size=[w, h], key=key, screen_quads=sq, status=status,
                                                         seeds=sorted(seeds_q),
                                                         ref_q=[ref_q[0], ref_q[1], None if ref_q[2] is None else np.asarray(ref_q[2]).tolist()]), ensure_ascii=False), encoding='utf-8')
    flagged = [i for i in matte_frames if metrics[i]['leak'] > LEAK_MAX]   # 連消色都壓不掉色幕
    pops = [i for i in pops if status[i] == 'tracked']
    # UI 相對螢幕的滑動：相鄰兩格都貼了 UI 時，四條邊到真實邊緣的距離變化（取四邊最大）。
    gap = [edge_gap(F[i], quads[i], key) if status[i] == 'tracked' else np.full(4, np.nan) for i in range(N)]
    slide = {i: float(np.nanmax(np.abs(gap[i]-gap[i-1]))) for i in range(1, N)
             if status[i] == status[i-1] == 'tracked' and not np.all(np.isnan(gap[i]-gap[i-1]))}
    sv = np.array(list(slide.values())) if slide else np.zeros(1)
    slide_stats = dict(median=round(float(np.median(sv)), 2), p95=round(float(np.percentile(sv, 95)), 2), frames_measured=len(slide))
    slid = sorted(i for i, v in slide.items() if v > SLIDE_MAX)
    # Matte-only is acceptable only as a brief fallback (a flip, a blurred whip, the phone sliding past the frame edge):
    # every run ≤ 4 frames and ≤ 3 % of the shot in total. More than that means the UI is missing, not a note.
    # Best-effort frames have UI (no solid key: core <= 1 %), so they do not count as missing UI; many of them still means
    # the shot needs a look (v0.11 review: old07's 5 effort frames looked fine yet failed the 3 % rule).
    long_matte = len(matte_frames) > .03*N or len(effort_frames) > .06*N or any(rb-ra >= 4 for ra, rb in runs(matte_frames, gap=1))
    verdict = 'NEEDS_REVIEW' if flagged or long_matte or final_bad else 'PASS_WITH_NOTES' if matte_frames or effort_frames or pops else 'PASS_AUTO_QA'
    (a.out_dir/'qa.json').write_text(json.dumps(dict(verdict=verdict, metrics=metrics, source=source, status=status, best_rejected=rejected,
                                                      matte_only=matte_frames, best_effort=effort_frames, final_recheck_failed=final_bad, slide=slide_stats, slide_frames=slid, possible_jumps=pops, flagged=flagged, tracker_lost=lost)), encoding='utf-8')
    tiles = []
    for s in sorted(seeds_q):
        t = F[s].copy(); cv.polylines(t, [np.int32(seeds_q[s])], True, (0, 0, 255), 4)
        cv.putText(t, f'seed {s}', (20, 60), 0, 2, (0, 0, 255), 4); tiles.append(cv.resize(t, (w*480//h, 480)))
    if tiles: cv.imencode('.png', np.hstack(tiles))[1].tofile(a.out_dir/'reference.png')   # 中文路徑也能寫
    subprocess.run(['ffmpeg', '-v', 'error', '-i', str(a.plate), '-i', str(a.out_dir/'candidate.mp4'), '-filter_complex',
                    '[0:v][1:v]hstack,scale=-2:720', '-map', '1:a?', '-c:v', 'libx264', '-crf', '20', '-pix_fmt', 'yuv420p',
                    str(a.out_dir/'review.mp4')], check=True)

    zh = lang == 'zh'
    L = lambda c, e: c if zh else e                    # 報告字串：中文 c、英文 e
    t = lambda i: f'{i}（{i/fps:.1f}s）' if zh else f'{i} ({i/fps:.1f}s)'
    color = L('綠' if key == 'green' else '藍', key)
    rng = lambda r: ', '.join(f'{ra}–{rb}' if ra != rb else str(ra) for ra, rb in r)
    paren = lambda x: L(f'（{x}）', f' ({x})')
    fr = lambda n: f'{n} frame' if n == 1 else f'{n} frames'   # English only
    m = re.fullmatch(r'(.*)_r(\d+)', a.out_dir.name)
    nxt = a.out_dir.with_name(f'{m[1]}_r{int(m[2])+1}' if m else f'{a.out_dir.name}_r2')
    n_fill = sum(x.startswith(("detect", "extrapolate", "interpolate")) for x in source)
    n_marker = sum(x.startswith("marker") for x in source)
    n_despill = sum("despill" in x for x in source); n_glare = sum("glare" in x for x in source); n_fast = sum("fast" in x for x in source)
    verdict_text = L({"PASS_AUTO_QA": "全片通過自動驗收", "PASS_WITH_NOTES": "通過自動驗收，另有下列格子請原速看一眼", "NEEDS_REVIEW": "有格段需要處理"},
                     {"PASS_AUTO_QA": "The whole shot passed automatic QA", "PASS_WITH_NOTES": "Passed automatic QA; watch the frames listed below at full speed",
                      "NEEDS_REVIEW": "Some frame ranges need work"})[verdict]
    seeds_txt = ", ".join(map(str, sorted(seeds_q)))
    rep = [L(f'# 手機螢幕合成報告：{a.plate.name}', f'# Phone screen composite report: {a.plate.name}'), '',
         L(f'- 結果：**{verdict_text}**', f'- Result: **{verdict_text}**'),
         L(f'- 色幕：{color}，{N} 格，{fps:g} fps，{w}×{h}', f'- Screen key: {color}, {N} frames, {fps:g} fps, {w}×{h}'),
         *([f'- {ui_note}'] if ui_note else []),
         L(f'- 種子幀：{seeds_txt}（四角畫在 reference.png，請先確認紅框貼著螢幕）',
           f'- Seed frames: {seeds_txt} (corners drawn in reference.png; first check that the red outline hugs the screen)'),
         L(f'- 貼上 UI：{status.count("tracked")} 格（其中 {n_fill} 格由偵測／前後格補位、{n_marker} 格由定位標記帶入、{n_despill} 格去溢色、{n_glare} 格反光處理、{n_fast} 格快速甩動）',
           f'- UI composited: {fr(status.count("tracked"))} ({n_fill} filled in by detection or neighbouring frames, {n_marker} carried over by tracking markers, '
           f'{n_despill} despilled, {n_glare} with glare handling, {n_fast} fast whip pans)'),
         L(f'- 只消色（螢幕壓暗、沒貼 UI）：{len(matte_frames)} 格', f'- Matte only (screen darkened, no UI): {fr(len(matte_frames))}'),
         L(f'- 盡力版（前後都通過、中間 1–4 格沒過驗收：照樣貼 UI，不壓黑）：{len(effort_frames)} 格',
           f'- Best effort (1–4 failing frames between passing ones; UI still composited, not darkened): {fr(len(effort_frames))}')
           + (paren(rng(runs(effort_frames, gap=1))) if effort_frames else ''),
         L(f'- 可能小跳動（每項驗收都過，但和前後格不連貫）：{len(pops)} 格',
           f'- Possible small jumps (pass every QA check but do not match the neighbouring frames): {fr(len(pops))}')
           + (paren(", ".join(map(str, pops))) if pops else ''),
         L(f'- UI 相對螢幕的滑動（UI 邊到綠幕真實邊的距離逐格變化）：中位數 {slide_stats["median"]} px、p95 {slide_stats["p95"]} px；超過 {SLIDE_MAX:g} px 的格子 {len(slid)} 格',
           f'- UI sliding on the screen (frame-to-frame change in the distance from the UI edge to the real screen edge): median {slide_stats["median"]} px, '
           f'p95 {slide_stats["p95"]} px; frames over {SLIDE_MAX:g} px: {len(slid)}')
           + (paren(rng(runs(slid, gap=1))) if slid else ''),
         L(f'- 看不到螢幕、保留原片：{status.count("hold")} 格', f'- Screen not visible, plate kept as is: {fr(status.count("hold"))}'), '']
    if prev: rep += [L(f'- 和上一輪 {a.prev} 合併：{sum(x.startswith("prev") for x in source)} 格沿用上一輪',
                       f'- Merged with the previous round {a.prev}: {fr(sum(x.startswith("prev") for x in source))} kept from the previous round'), '']
    if final_bad:
        bad = ", ".join(f"{ra}–{rb}" for ra, rb in runs(final_bad, gap=1))
        rep += [L('## 最終成品複驗沒過', '## Final render failed the recheck'), '',
                L(f'這些格子用灰色代用 UI 驗收通過，但換成真 UI、做完收尾後，實際像素有漏色或畫錯位置：{bad}。請看 review.mp4 的這幾格。',
                  f'These frames passed QA with the grey stand-in UI, but after the real UI and the finishing passes the actual pixels leak key colour '
                  f'or land in the wrong place: {bad}. Check these frames in review.mp4.'), '']
    new_seeds = []
    if matte_frames:
        rep += [L('## 只消色或待處理的格段', '## Matte-only or unresolved ranges'), '',
                L('原速看 review.mp4：手機翻面、甩動模糊、進出畫面的短暫幾格壓暗通常看不出來；如果這段需要清楚的 UI，就照建議處理。',
                  'Watch review.mp4 at full speed: a few darkened frames while the phone flips, blurs in a whip pan, or enters or leaves the frame '
                  'are usually invisible. If a range needs a clear UI, follow the suggestion.'), '',
                L('| 格段 | 狀況 | 建議 |', '| Frames | Issue | Suggestion |'), '|---|---|---|']
        for ra, rb in runs(matte_frames):
            n = rb-ra+1
            why = L('連消色都壓不掉色幕', 'Key colour still shows even with matte only') if any(i in flagged for i in range(ra, rb+1)) else \
                L(f'找不到通過驗收的四角，只消色（{n} 格{"，太長，算未完成" if rb-ra >= 4 else ""}）',
                  f'No corners passed QA, so matte only ({fr(n)}{"; too long, counts as unfinished" if rb-ra >= 4 else ""})')
            cand = [i for i in range(ra, rb+1) if i not in seeds_q and screen_quad(F[i], key)]
            if any(ra-2 <= s <= rb+2 for s in seeds_q):
                fix = L('這段已加過種子，自動無法再改善：要 UI 就交人工四角／遮罩',
                        'Seeds were already added here and automation cannot improve it further: for a UI, hand it over for manual corners or a mask')
            elif cand:
                pick = cand[len(cand)//2]; new_seeds.append(pick)
                fix = L(f'加種子幀重追（建議第 {pick} 格）', f'Add a seed frame and retrack (suggested: frame {pick})')
            else:
                fix = L('這段沒有完整螢幕可當種子：要 UI 就交人工四角／遮罩',
                        'No full screen in this range to use as a seed: for a UI, hand it over for manual corners or a mask')
            rep.append(f'| {t(ra)} – {t(rb)} | {why} | {fix} |')
        rep.append('')
    ui_flags = (f' --ui-turn {a.ui_turn}' if a.ui_turn else '')+(f' --ui-start {a.ui_start:g}' if a.ui_start else '')+(f' --ui-end {a.ui_end}' if a.ui_end != 'hold' else '')+(f' --lang {a.lang}' if a.lang != 'auto' else '')
    rep += [L('## 下一輪', '## Next round'), '']
    if new_seeds:
        seeds = ','.join(map(str, sorted(set(seeds_q) | set(new_seeds))))
        rep += [L('加入建議的種子幀，並保留這一輪較好的格：', 'Add the suggested seed frames and keep the better frames from this round:'), '', '```',
              f'python scripts/auto.py --plate "{a.plate}" --ui "{a.ui}" --out-dir "{nxt}" --prev "{a.out_dir}" --seeds {seeds}' + ui_flags,
              '```', '']
    hand_req = L(f'手指泛{color}又有鋸齒', f'{key} fingers and jagged edges')
    edge_req = L(f'螢幕邊緣漏{color}光', f'{key} leak at the screen edge')
    rep += [L('其他狀況（看 review.mp4 後依現象選用，都沿用這一輪的 track.json）：', 'Other issues (pick by what you see in review.mp4; all of these reuse this round\'s track.json):'), '',
          L(f'- 手指泛{color}或邊緣鋸齒：', f'- {key.capitalize()} spill on fingers, or jagged edges: ')
          + f'`python scripts/phone_ui.py run --request "{hand_req}" --plate "{a.plate}" --track "{a.out_dir}/track.json" --ui "{a.ui}" --key {key} --out-dir \"{a.out_dir}_hand\"`',
          L(f'- 螢幕邊緣漏色：把上面的 --request 換成 "{edge_req}"', f'- Key leaking at the screen edge: change --request above to "{edge_req}"'),
          L('- UI 方向不對（橫拿時上下顛倒）：同一行指令加 `--ui-turn 180`（或 90／270）', '- UI facing the wrong way (upside down when the phone is held sideways): add `--ui-turn 180` (or 90/270) to the same command'),
          L('- 自動修不好的格段：照表中格號交給人工（剪輯軟體的四角定位或遮罩）', '- Ranges automation cannot fix: hand the frame numbers in the table over for manual work (corner pinning or masks in your editor)'), '',
          L('自動驗收看「露色幕」「UI 是否蓋在螢幕上」和「UI 相對螢幕的滑動」，看不出反光、遮擋、景深是否自然；最後一定要看 review.mp4。',
            'Automatic QA checks for exposed key colour, whether the UI covers the screen, and how much the UI slides on the screen. '
            'It cannot tell whether reflections, occlusion and depth of field look natural, so always watch review.mp4 before you finish.')]
    (a.out_dir/'report.md').write_text('\n'.join(rep), encoding='utf-8')
    print(json.dumps(dict(status=verdict, key=key, seeds=sorted(seeds_q), matte_only_ranges=runs(matte_frames), best_effort_ranges=runs(effort_frames, gap=1), possible_jumps=pops, slide=slide_stats, slide_frames=runs(slid, gap=1),
                          flagged_ranges=runs(flagged), final_recheck_failed=runs(final_bad, gap=1), report=str(a.out_dir/'report.md'), ui_sync=ui_note,
                          next_seeds=sorted(set(new_seeds))), ensure_ascii=False))
    return 0

if __name__ == '__main__':
    sys.exit(main())
