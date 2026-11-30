import time, numpy as np
from world import *
import world as Wd
present = to_start('r_elbow_pitch', -20.0)
print({k: round(v,2) for k,v in present.items()})
rng = np.random.default_rng(0)
pts = np.array([0.3,-0.3,0.95]) + rng.normal(scale=0.15, size=(400,3))
for (p,y) in ((39,-55),(10,0),(55,20),(0,120)):
    set_neck(p,y)
    t=time.time(); L=render_eye('left_camera'); Rr=render_eye('right_camera'); dt=time.time()-t
    named=[{'name':str(i),'xyz':list(map(float,x))} for i,x in enumerate(pts)]
    ref=SG.grade_swept_points(L['depth'],L['seg'],named,L['pos'],L['mat'],L['fovy'],TOL,BODY)
    g=grade_vec(L,pts)
    rs=np.array([r['seen'] for r in ref]); rf=np.array([r['in_frame'] for r in ref])
    assert (rs==g['seen']).all() and (rf==g['inframe']).all(), (p,y)
    ro=[BODY.get(g['occ'][i]) if g['occ'][i]>=0 else None for i in range(len(pts))]
    dif=sum(1 for i,r in enumerate(ref) if r['nearest_occluder']!=ro[i])
    # compare gaze framing with the render
    mg=gaze.point_margins(pts,p,y,gaze.cameras_for_zoom('out'))>=0
    both=g['inframe']&grade_vec(Rr,pts)['inframe']
    print((p,y),'render s/pair %.3f'%dt,'seen',int(g['seen'].sum()),'inframe',int(g['inframe'].sum()),'occ-name diffs',dif,'gaze-vs-render framing mismatches',int((mg!=both).sum()))
