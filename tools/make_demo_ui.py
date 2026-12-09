"""Draw an animated chat-app UI (our own drawing, no third-party assets) for demos and video-UI tests.
usage: python tools/make_demo_ui.py OUT.mp4 [seconds=8]   -> 720x1560, 30 fps"""
import sys
import numpy as np, cv2 as cv

W, H, FPS = 720, 1560, 30
BG, BAR, ACC, IN_BUB, TXT = (246, 244, 242), (59, 41, 30), (229, 70, 79), (232, 228, 224), (40, 30, 25)
MSGS = [('in', 'Is the shot ready?'), ('out', 'Almost. Compositing the UI now'), ('in', 'Green screen on the phone?'),
        ('out', 'Yes. Tracked and keyed'), ('in', 'Reflections too?'), ('out', 'Kept on the glass'), ('in', 'Send it!')]
FONT = cv.FONT_HERSHEY_DUPLEX

def rrect(img, x0, y0, x1, y1, r, col):
    cv.rectangle(img, (x0+r, y0), (x1-r, y1), col, -1, cv.LINE_AA); cv.rectangle(img, (x0, y0+r), (x1, y1-r), col, -1, cv.LINE_AA)
    for cx, cy in ((x0+r, y0+r), (x1-r, y0+r), (x0+r, y1-r), (x1-r, y1-r)): cv.circle(img, (cx, cy), r, col, -1, cv.LINE_AA)

def frame(t):
    img = np.full((H, W, 3), BG, np.uint8)
    shown = [m for k, m in enumerate(MSGS) if t >= .4+1.0*k]
    y = H-210                                         # newest message sits above the input bar; older ones scroll up
    for k, (side, text) in reversed(list(enumerate(shown))):
        age = t-(.4+1.0*k); rise = int(60*max(0., 1-age/.25))   # slides up into place over 0.25 s
        (tw, th), _ = cv.getTextSize(text, FONT, .9, 2); bw, bh = tw+56, 84
        x0 = 40 if side == 'in' else W-40-bw
        rrect(img, x0, y-bh+rise, x0+bw, y+rise, 34, IN_BUB if side == 'in' else ACC)
        cv.putText(img, text, (x0+28, y-30+rise), FONT, .9, TXT if side == 'in' else (255, 255, 255), 2, cv.LINE_AA)
        y -= bh+26
    nxt = len(shown)                                  # typing dots before the next incoming message
    if nxt < len(MSGS) and MSGS[nxt][0] == 'in' and t >= .4+1.0*nxt-.6:
        rrect(img, 40, H-294, 170, H-210, 34, IN_BUB)
        for d in range(3):
            cv.circle(img, (78+d*28, H-252-int(8*max(0., np.sin(t*9-d)))), 9, (150, 140, 130), -1, cv.LINE_AA)
    cv.rectangle(img, (0, 0), (W, 210), BAR, -1)      # header with status bar
    cv.putText(img, '9:41', (36, 52), FONT, .9, (255, 255, 255), 2, cv.LINE_AA)
    cv.rectangle(img, (W-110, 30), (W-50, 56), (255, 255, 255), 2, cv.LINE_AA); cv.rectangle(img, (W-106, 34), (W-62, 52), (255, 255, 255), -1)
    cv.circle(img, (96, 145), 38, ACC, -1, cv.LINE_AA); cv.putText(img, 'K', (80, 160), FONT, 1.2, (255, 255, 255), 2, cv.LINE_AA)
    cv.putText(img, 'Kai', (156, 140), FONT, 1.1, (255, 255, 255), 2, cv.LINE_AA)
    cv.putText(img, 'online', (158, 176), FONT, .7, (180, 200, 170), 1, cv.LINE_AA)
    cv.rectangle(img, (0, H-170), (W, H), (255, 255, 255), -1)   # input bar
    rrect(img, 30, H-140, W-140, H-60, 40, (236, 233, 230)); cv.putText(img, 'Message', (66, H-88), FONT, .9, (160, 150, 140), 1, cv.LINE_AA)
    cv.circle(img, (W-75, H-100), 40, ACC, -1, cv.LINE_AA)
    cv.fillConvexPoly(img, np.int32([[W-92, H-120], [W-52, H-100], [W-92, H-80]]), (255, 255, 255), cv.LINE_AA)
    return img

if __name__ == '__main__':
    out, secs = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 8.
    vw = cv.VideoWriter(out, cv.VideoWriter_fourcc(*'mp4v'), FPS, (W, H))
    for i in range(int(secs*FPS)): vw.write(frame(i/FPS))
    vw.release()
