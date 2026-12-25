"""Measure the state of real PhysVid friction videos from the video itself.

No labels, no simulator: OpenCV only. The camera is fixed and the pushed
object is the only thing that moves, so:
  1. motion region = pixels that change between frames early in the clip;
  2. corner features inside it are followed with Lucas-Kanade optical flow;
  3. object position = median of the tracked points; object size = the
     diagonal of the motion region's bounding box (pixels).
Output per video: speed per frame in object-sizes/frame (scale-free, so
different camera distances are comparable), the input for the friction
equation s_{t+1} = s_t - k.

  python scripts/bench/track_friction.py --root ~/sarayu/bench/physvid \
      --out feats/physvid_real/friction_tracks.json
"""

import argparse
import glob
import json
import os

import cv2
import numpy as np


def read_gray(path, width=480):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        h = int(f.shape[0] * width / f.shape[1])
        frames.append(cv2.cvtColor(cv2.resize(f, (width, h)), cv2.COLOR_BGR2GRAY))
    cap.release()
    return frames


def track(path):
    fr = read_gray(path)
    if len(fr) < 10:
        return None
    # motion energy: where things change most over the clip
    diffs = np.stack([cv2.absdiff(fr[i], fr[i - 1]) for i in range(1, len(fr))])
    energy = diffs.astype(np.float32).sum(0)
    thr = np.percentile(energy, 99.0)
    mask = (energy >= thr).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h = stats[k, :4]
    size = float(np.hypot(w, h))
    # first frame with motion inside the region; features from just before it
    per = diffs[:, y:y + h, x:x + w].reshape(len(diffs), -1).mean(1)
    t0 = int(np.argmax(per > 0.2 * per.max()))
    start = max(0, t0 - 1)
    roi = np.zeros_like(fr[start])
    roi[y:y + h, x:x + w] = 255
    p0 = cv2.goodFeaturesToTrack(fr[start], maxCorners=60, qualityLevel=0.01, minDistance=4, mask=roi)
    if p0 is None or len(p0) < 4:
        return None
    pos = [np.median(p0[:, 0], 0)]
    pts = p0
    for t in range(start + 1, len(fr)):
        p1, st, _ = cv2.calcOpticalFlowPyrLK(fr[t - 1], fr[t], pts, None, winSize=(21, 21), maxLevel=3)
        good = st[:, 0] == 1
        if good.sum() < 3:
            break
        pts = p1[good].reshape(-1, 1, 2)
        pos.append(np.median(pts[:, 0], 0))
    pos = np.array(pos)
    speed = np.linalg.norm(np.diff(pos, axis=0), axis=1) / size  # object-sizes per frame
    return {'speed': speed.tolist(), 'size_px': size, 'start': start, 'n_points': int(len(p0))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    vids = sorted(glob.glob(f'{a.root}/video_zips/friction_*/7.18_friction_test3*/**/*_rgb.mp4', recursive=True))
    out = {}
    for i, v in enumerate(vids):
        r = track(v)
        if r is not None:
            out[os.path.basename(v)[:-len('_rgb.mp4')]] = r
        if i % 50 == 0:
            print(f'[track] {i}/{len(vids)} ok={len(out)}', flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, 'w'))
    print(f'[track] wrote {len(out)}/{len(vids)} tracks -> {a.out}')


if __name__ == '__main__':
    main()
