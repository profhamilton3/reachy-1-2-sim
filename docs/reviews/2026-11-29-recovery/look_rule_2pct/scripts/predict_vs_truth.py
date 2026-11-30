import sys, numpy as np, time
from world import *
from reachy_ai.tasks.recovery import visibility as V
label, joint, off = sys.argv[1], sys.argv[2], float(sys.argv[3])
if len(sys.argv)>4: V.GROW_PIXELS=float(sys.argv[4])
z = np.load('out/%s.npz' % label, allow_pickle=True)
U = z['U']
present = to_start(joint, off)
live = objects()
sc = scene
from reachy_ai.tasks.recovery.check import live_scene
vm = V.VisibilityModel.for_start([present[n] for n in R.ARM7], present['r_gripper'], live_scene(sc, live))
rng = np.random.default_rng(1)
sel = rng.choice(len(U), size=min(3000, len(U)), replace=False); P = U[sel]
poses = [(float(p), float(y)) for p in rng.uniform(-45, 64, 40) for y in [rng.uniform(-159, 159)]]
poses += [(39, -55), (51, -63), (-45, -79), (64, -16), (30, 0), (55, 20)]
tp = fp = fn = tn = 0; tt = 0
for (p, y) in poses:
    t = time.time(); pr = vm.visible(P, p, y); tt += time.time() - t
    set_neck(p, y)
    gl = grade_vec(render_eye('left_camera'), P); gr = grade_vec(render_eye('right_camera'), P)
    truth = gl['seen'] & gr['seen']; pred = pr['both']
    fr = gl['inframe'] & gr['inframe']
    pred = pred[fr]; truth = truth[fr]
    tp += int((pred & truth).sum()); fp += int((pred & ~truth).sum()); fn += int((~pred & truth).sum()); tn += int((~pred & ~truth).sum())
n = max(tp + fp + fn + tn, 1)
print(label, 'points %d poses %d | agree %.2f%% | false-visible (pred seen, truth hidden) %d (%.2f%% of truth-hidden) false-hidden %d | predict ms/pose %.1f' % (len(P), len(poses), 100*(tp+tn)/n, fp, 100*fp/max(fp+tn,1), fn, 1000*tt/len(poses)))
print(' truth seen frac %.3f predicted seen frac %.3f' % ((tp+fn)/n, (tp+fp)/n))
