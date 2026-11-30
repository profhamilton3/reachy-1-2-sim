"""Annotated renders of the worst case: usage images.py LABEL JOINT OFFSET CAND_ID POSE_KIND OUT.png
POSE_KIND: b0|b1|a0|... (first greedy pose, etc.) or 'P,Y'."""
import sys, json
import numpy as np
from PIL import Image, ImageDraw
from world import *
label, joint, off, cand, kind, outp = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4], sys.argv[5], sys.argv[6]
z = np.load('out/%s.npz' % label, allow_pickle=True)
U = z['U']; ids = list(z['cand_ids']); k = ids.index(cand)
idx = np.array(z['idx'][k], int); ever = z['ever']
if ',' in kind: p, y = map(float, kind.split(','))
else:
    arr = z['b_poses'][k] if kind[0] == 'b' else z['a_poses'][k]
    p, y = arr[int(kind[1:])]
present = to_start(joint, off)
set_neck(p, y)
pts = U[idx]
GCOL = {'torso': (255, 140, 0), 'pedestal': (255, 140, 0), 'head': (255, 255, 0), 'l_arm': (0, 200, 255), 'r_arm': (255, 0, 255),
        'parts': (0, 255, 255), 'env': (80, 120, 255)}
def grp(i):
    n = BODY[i]
    if n in ('torso', 'pedestal'): return 'torso'
    if n.startswith('head') or 'antenna' in n: return 'head'
    if n.startswith('l_'): return 'l_arm'
    if n.startswith('r_'): return 'r_arm'
    if n in free: return 'parts'
    return 'env'
for cam, fn in (('left_camera', 'L'), ('right_camera', 'R')):
    e = render_eye(cam, rgb=True)
    g = grade_vec(e, pts)
    img = Image.fromarray(e['rgb']).convert('RGB'); dr = ImageDraw.Draw(img)
    f = (H / 2) / math.tan(math.radians(e['fovy']) / 2)
    cnt = {'seen': 0}
    for j, q in enumerate(pts):
        pr = project_point(q, e['pos'], e['mat'], e['fovy'], W, H)
        if not pr['in_frame']: continue
        u_, v_ = pr['u'], pr['v']
        if g['seen'][j]: col = (0, 255, 0); cnt['seen'] += 1; r = 2
        else:
            gname = grp(int(g['occ'][j])) if g['occ'][j] >= 0 else 'env'
            col = GCOL[gname]; cnt[gname] = cnt.get(gname, 0) + 1; r = 2
        dr.ellipse([u_ - r, v_ - r, u_ + r, v_ + r], fill=col)
        if not ever[idx[j]]:
            dr.ellipse([u_ - 4, v_ - 4, u_ + 4, v_ + 4], outline=(255, 255, 255))
    txt = ['%s %s  %s  neck pitch %.1f yaw %.1f  eye %s' % (label, joint, cand, p, y, fn),
           'green=seen  other colours = hidden by: orange torso, magenta right arm, yellow head, blue board/table, cyan parts',
           'white ring = unseen from EVERY neck pose evaluated',
           'in frame: %s of %d points' % (sum(cnt.values()), len(pts))]
    txt.append('  ' + ', '.join('%s %d' % kv for kv in cnt.items()))
    dr.rectangle([0, 0, W, 14 * len(txt) + 4], fill=(0, 0, 0))
    for i, t in enumerate(txt): dr.text((4, 2 + 14 * i), t, fill=(255, 255, 255))
    img.save(outp.replace('.png', '_%s.png' % fn))
print('ok', outp)
