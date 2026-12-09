"""Validate structural consistency of a phone screen tracking JSON. No vision model."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path
VALID={"TRACKED","PARTIAL","MATTE_ONLY","HOLD","MANUAL_REVIEW"}
DRAW={"TRACKED","PARTIAL"}
def cross(a,b,c):
    return (b[0]-a[0])*(c[1]-b[1])-(b[1]-a[1])*(c[0]-b[0])
def inside(p,w,h):
    return -.5 <= p[0] <= w-.5 and -.5 <= p[1] <= h-.5
def finite(x):
    return type(x) in (int,float) and math.isfinite(x)
def valid_track(d):
    if not isinstance(d,dict):raise ValueError("JSON root must be an object")
    size=d.get("size");fps=d.get("fps");frames=d.get("frames");n=d.get("frame_count")
    if not isinstance(size,list) or len(size)!=2 or any(type(x)!=int or x<=0 for x in size):
        raise ValueError("size must be [width, height] with positive integers")
    if not finite(fps) or fps<=0:raise ValueError("invalid fps")
    if not isinstance(frames,list) or type(n)!=int or n<=0 or len(frames)!=n:
        raise ValueError("frame_count does not match a nonempty frame list")
    w,h=size;counts=Counter()
    for i,row in enumerate(frames):
        if not isinstance(row,dict) or type(row.get("frame"))!=int or row["frame"]!=i:
            raise ValueError(f"frame {i}: indexes must be contiguous and 0-based")
        status=row.get("state");q=row.get("corners")
        if not isinstance(status,str) or status not in VALID:
            raise ValueError(f"frame {i}: unknown state")
        counts[status]+=1
        if status not in DRAW:
            if q is not None:raise ValueError(f"frame {i}: {status} cannot request projection")
            continue
        if not isinstance(q,list) or len(q)!=4 or any(
            not isinstance(pt,list) or len(pt)!=2 or not all(finite(x) for x in pt) for pt in q
        ):raise ValueError(f"frame {i}: invalid corners")
        if min(cross(q[j-1],q[j],q[(j+1)%4]) for j in range(4))<=1e-3:
            raise ValueError(f"frame {i}: nonconvex, reversed, or degenerate geometry")
        if status=="TRACKED" and not all(inside(pt,w,h) for pt in q):
            raise ValueError(f"frame {i}: out-of-frame corner must be PARTIAL")
        if max(pt[0] for pt in q)<0 or min(pt[0] for pt in q)>=w or max(pt[1] for pt in q)<0 or min(pt[1] for pt in q)>=h:
            raise ValueError(f"frame {i}: wholly off-canvas geometry must not be projected")
    return counts
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("track",type=Path)
    args=p.parse_args()
    try:
        rows=valid_track(json.loads(args.track.read_text(encoding="utf-8")))
    except (OSError,ValueError) as e:
        p.exit(1,f"STRUCTURAL CHECK FAILED: {e}\n")
    print(json.dumps({"structural_check":"ok","states":rows,"visual_check":"not performed"},ensure_ascii=False))
if __name__=="__main__":
    main()
