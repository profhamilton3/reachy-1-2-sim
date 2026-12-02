"""#255: why the prisms' corners are cut 0.3 mm.

A right-isosceles prism (legs 49 mm, h 70 mm) alone on MuJoCo's floor PLANE, 30 s,
with the pool's friction and solref.  chamfer 0 is the plain triangle: two contacts,
11 mm of creep.  A 0.3 mm cut on each corner (a hexagon) gives three contacts and a
settle of 0.17 mm.  `xext_mm` is the resulting width of the end (nominal 49).
No scene, no server: python3 prism_floor_contact.py
"""
import mujoco, numpy as np, math
H=0.035; A=0.0245
def hexa(c):
    # triangle (-A,-A),(A,-A),(-A,A) with each corner cut by c along both edges
    P=[np.array(p,float) for p in [(-A,-A),(A,-A),(-A,A)]]
    out=[]
    for i in range(3):
        a,b,n=P[i],P[(i+1)%3],P[(i-1)%3]
        for q in (b,n):
            d=(q-a)/np.linalg.norm(q-a); out.append(a+c*d)
    return out
def xml(c, ground):
    pts=hexa(c) if c else [(-A,-A),(A,-A),(-A,A)]
    v=" ".join(f"{x} {y} {-H}" for x,y in pts)+" "+" ".join(f"{x} {y} {H}" for x,y in pts)
    g = '<geom type="plane" size="2 2 .1" friction="0.8 0.01 0.001"/>' if ground=="plane" else '<geom type="box" size="1 1 0.1" pos="0 0 -0.1" friction="0.8 0.01 0.001"/>'
    return f'<mujoco><option timestep="0.002"/><asset><mesh name="p" vertex="{v}"/></asset><worldbody>{g}<body pos="0 0 {H}"><freejoint/><geom type="mesh" mesh="p" mass="0.195" friction="0.8 0.01 0.001" solref="0.01 1"/></body></worldbody></mujoco>', pts
def run(c, ground, T=30):
    s,pts=xml(c,ground); m=mujoco.MjModel.from_xml_string(s); d=mujoco.MjData(m); mujoco.mj_forward(m,d); p0=d.qpos[:3].copy()
    for _ in range(int(T/m.opt.timestep)): mujoco.mj_step(m,d)
    xs=[p[0] for p in pts]; ys=[p[1] for p in pts]
    return dict(creep_mm=round(1000*float(np.linalg.norm(d.qpos[:3]-p0)),3), ncon=d.ncon, tilt=round(math.degrees(math.acos(min(1,d.xmat[1][8]))),3), xext_mm=round(1000*(max(xs)-min(xs)),3))
for c in (0, 0.0003, 0.0005, 0.001, 0.002):
    print("chamfer",c, run(c,"plane"))
