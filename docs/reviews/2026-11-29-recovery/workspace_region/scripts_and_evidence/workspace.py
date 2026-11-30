"""The WORKSPACE of the look, derived from the scene file only (analysis harness, #213, 2026-11-30).

  footprint  = the xy extent of the scene's TABLETOP object (`scene.table`: the object tagged `tabletop`,
               semantic_class furniture.table; in FWDCenterLabMCC.yaml it IS the board: 0.5868 x 0.6985 m,
               resting on the rig frame).  The scene declares no separate work area or rig bounds field;
               `world` carries only gravity, floor, lights.  The rig frame's rails (tag `rig-frame`) lie
               BELOW the table top and behind it; they are not a work surface.
  surface z  = `scene.table_surface_z` (table centre z + half thickness).
  height     = HEIGHT above the surface: the highest the routes and the crane put the tip or a part:
               max(rig_routes.POINT_LIFT_MAX, CraneSpec.via_rungs * CraneSpec.rung_m + the tallest
               manipulable object of the scene).
Nothing is typed by hand: a rig or scene change moves the volume.
"""
import sys
ROOT = '<repo>'
sys.path[:0] = [ROOT + '/src', ROOT + '/native_mujoco']
from reachy_ai.scene.awareness import SceneModel
from reachy_ai.motion import rig_routes as R
from reachy_ai.tasks import crane_pick_live as C

def derive(scene_path, height=None, footprint='table', keepout_m=None):
    sc = SceneModel.from_yaml(scene_path)
    t = sc.table
    tx, ty = t.center[0], t.center[1]
    hx, hy = t.size[0] / 2.0, t.size[1] / 2.0
    surface = sc.table_surface_z
    tall = max((o.size[2] for o in sc.objects.values() if 'manipulable' in o.tags and o.size and o.size[2]), default=0.0)
    # compounds / cylinders whose size[2] may be None: use top_z - bottom of the object
    tall2 = max((o.top_z - o.bottom_z for o in sc.objects.values() if 'manipulable' in o.tags), default=0.0)
    tall = max(tall, tall2)
    spec = C.CraneSpec()
    crane_reach = spec.via_rungs * spec.rung_m + tall
    H = max(R.POINT_LIFT_MAX, crane_reach) if height is None else float(height)
    if footprint == 'table':
        x0, x1, y0, y1 = tx - hx, tx + hx, ty - hy, ty + hy
    else:   # the taped grid: every object tagged `grid` (cells, borders, tape)
        xs, ys = [], []
        for o in sc.objects.values():
            if 'grid' in o.tags or 'grid-cell' in o.tags:
                xs += [o.center[0] - o.size[0] / 2, o.center[0] + o.size[0] / 2]
                ys += [o.center[1] - o.size[1] / 2, o.center[1] + o.size[1] / 2]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    keep = []
    if keepout_m is not None:
        # the robot's FIXED bodies (visibility.static_primitives, from the compiled model): their xy extent,
        # grown by keepout_m, is carved out of the footprint up to the height cap
        from reachy_ai.tasks.recovery import visibility as V
        for p in V.static_primitives():
            if p.kind == 'box':
                import numpy as np
                half = np.abs(np.array(p.rot)) @ np.array(p.half)
                keep.append((p.a[0] - half[0], p.a[0] + half[0], p.a[1] - half[1], p.a[1] + half[1]))
            else:
                keep.append((p.a[0] - p.r, p.a[0] + p.r, p.a[1] - p.r, p.a[1] + p.r))
        keep = [(a - keepout_m, b + keepout_m, c - keepout_m, d + keepout_m) for a, b, c, d in keep]
    return dict(x0=x0, x1=x1, y0=y0, y1=y1, z0=surface, z1=surface + H, height=H, tallest=tall,
                crane_reach=crane_reach, point_lift_max=R.POINT_LIFT_MAX, footprint=footprint, keepout=keep, keepout_m=keepout_m)

def inside(xyz, ws):
    import numpy as np
    p = np.asarray(xyz, float).reshape(-1, 3)
    ok = ((p[:, 0] >= ws['x0']) & (p[:, 0] <= ws['x1']) & (p[:, 1] >= ws['y0']) & (p[:, 1] <= ws['y1'])
          & (p[:, 2] > ws['z0']) & (p[:, 2] <= ws['z1']))
    for a, b, c, d in ws.get('keepout') or []:
        ok &= ~((p[:, 0] >= a) & (p[:, 0] <= b) & (p[:, 1] >= c) & (p[:, 1] <= d))
    return ok

if __name__ == '__main__':
    import json
    for fp in ('table', 'grid'):
        print(fp, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in derive(ROOT + '/scenes/FWDCenterLabSivaPool.yaml', footprint=fp).items()}))
    sc = SceneModel.from_yaml(ROOT + '/scenes/FWDCenterLabSivaPool.yaml')
    print('tabletop', sc.table.id, sc.table.center, sc.table.size, 'surface', sc.table_surface_z)
    print([ (o.id, round(o.top_z - o.bottom_z, 4)) for o in sc.objects.values() if 'manipulable' in o.tags and (o.top_z - o.bottom_z) > 0.09])
