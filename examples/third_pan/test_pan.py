"""python test_pan.py: is the pan's inside true, does food stay in it, does it stand still, does a second one nest. MuJoCo. Writes tests.json; exits 1 if a check fails."""
import json, math, sys, numpy as np, mujoco as mj, trimesh, pan
R = []


def check(n, v, ok, u): R.append(dict(test=n, value=round(float(v), 3), unit=u, ok=bool(ok))); print("PASS" if ok else "FAIL", n, "|", round(float(v), 3), u, flush=True)


m = mj.MjModel.from_xml_path("third_pan.xml"); d = mj.MjData(m); mj.mj_forward(m, d); rng = np.random.default_rng(1); t = pan.mesh(); E = []
# rays from the middle axis to the wall: how far the collision surface is from the visible inside
gr = np.zeros(6, np.uint8); gr[3] = 1; look = trimesh.ray.ray_triangle.RayMeshIntersector(t)
O, V = [], []
for _ in range(3000): z = rng.uniform(0.0012, pan.H - 0.004); a = rng.uniform(0, 2*math.pi); O.append([rng.uniform(-.09, .09), rng.uniform(-.03, .03), z]); V.append([math.cos(a), math.sin(a), 0])
O, V = np.array(O), np.array(V); loc, idx, _ = look.intersects_location(O, V, multiple_hits=False); far = {i: np.linalg.norm(p - O[i]) for p, i in zip(loc, idx)}; n = trimesh.triangles.normals(t.triangles)[0]; tri = look.intersects_first(O, V); miss = 0
for i, r in far.items():
    gid = np.zeros(1, np.int32); q = mj.mj_ray(m, d, O[i], V[i], gr, 1, -1, gid)
    if q < 0 or q > r + 0.02: miss += 1
    else: E.append(abs(q - r)*abs(V[i]@n[tri[i]]))
down = 0; lo = pan.outline(0, 24); ok = 0
from matplotlib.path import Path as MP
pth = MP(lo)
while ok < 3000:                                                     # and straight down at the floor, corners included
    q = [rng.uniform(lo[:, 0].min(), lo[:, 0].max()), rng.uniform(lo[:, 1].min(), lo[:, 1].max())]
    if not pth.contains_point(q): continue
    ok += 1; gid = np.zeros(1, np.int32); h = mj.mj_ray(m, d, np.array([*q, 0.05]), np.array([0, 0, -1.0]), gr, 1, -1, gid); down += (h < 0 or h > 0.0505)
check("holes in the wall, of 3,000 rays", miss, miss == 0, "rays"); check("holes in the floor, of 3,000 rays", down, down == 0, "rays"); check("collision surface against the visible inside, worst", max(E)*1000, max(E) < 0.0010, "mm"); check("the same, average", np.mean(E)*1000, np.mean(E) < 0.0004, "mm")


def scene(food=0, pans=1, shake=False):
    s = mj.MjSpec(); s.option.timestep = 0.002; s.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST; s.option.cone = mj.mjtCone.mjCONE_ELLIPTIC; s.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_PLANE, size=[2, 2, .1], friction=[0.4, .005, .0001])
    for i in range(pans): c = mj.MjSpec.from_file("third_pan.xml"); s.worldbody.add_frame(pos=[0, 0, 0.0008 + i*0.05]).attach_body(c.worldbody.first_body(), f"p{i}_", "")
    for i in range(food):                                            # diced food: 12 mm cubes, 2 g, turned at random
        u = rng.normal(size=4); b = s.worldbody.add_body(name=f"f{i}", pos=[-0.099 + 0.022*(i % 10) + rng.uniform(-.0015, .0015), -0.033 + 0.022*((i//10) % 4) + rng.uniform(-.0015, .0015), 0.03 + 0.026*(i//40)], quat=u/np.linalg.norm(u)); b.add_freejoint(); b.add_geom(type=mj.mjtGeom.mjGEOM_BOX, size=[.006, .006, .006], mass=0.002, friction=[0.5, .005, .0001])
    m = s.compile(); d = mj.MjData(m); mj.mj_forward(m, d); return m, d


m, d = scene(); [mj.mj_step(m, d) for _ in range(500)]; p0 = d.qpos[:7].copy(); [mj.mj_step(m, d) for _ in range(1500)]; check("empty, it stands still for 3 s", np.abs(d.qpos[:7] - p0).max()*1000, np.abs(d.qpos[:7] - p0).max() < 2e-4, "mm")
m, d = scene(food=320); inside = lambda: sum(1 for i in range(320) if (lambda q: abs(q[0]) < pan.LX/2 and abs(q[1]) < pan.LY/2 and q[2] > -0.001)(d.xmat[m.body("p0_third_pan").id].reshape(3, 3).T@(d.body(f"f{i}").xpos - d.xpos[m.body("p0_third_pan").id])))
for _ in range(1000): mj.mj_step(m, d)
check("320 diced pieces (0.6 kg) dropped in: still inside", inside(), inside() == 320, "of 320")
def deepest():                                                       # how far the lowest corner of any piece reaches into the floor
    B = m.body("p0_third_pan").id; A = d.xmat[B].reshape(3, 3); w = 1.0; K = np.array([[x, y, z] for x in (-.006, .006) for y in (-.006, .006) for z in (-.006, .006)])
    for i in range(320): q = d.body(f"f{i}"); w = min(w, ((q.xpos + K@q.xmat.reshape(3, 3).T - d.xpos[B])@A)[:, 2].min())
    return (pan.SHEET - w)*1000


for _ in range(500): mj.mj_step(m, d)
check("at rest, the deepest a piece sinks into the floor", deepest(), deepest() < 0.4, "mm")
b = m.body("p0_third_pan").id; p0 = d.xpos[b].copy(); t0 = d.time
while d.time - t0 < 4:                                               # carried by its rim: up 80 mm, then side to side, 60 mm at 1.2 Hz (3.4 m/s2)
    u = d.time - t0; z = p0[2] + 0.08*min(u, 1); x = p0[0] + (0.06*math.sin(2*math.pi*1.2*(u - 1)) if u > 1 else 0); a = m.joint("p0_third_pan").qposadr[0] if m.joint("p0_third_pan").type[0] == 0 else 0; dv = m.joint("p0_third_pan").dofadr[0]; q = d.qpos[a:a+7]; v = d.qvel[dv:dv+6]
    d.xfrc_applied[b, :3] = 6000*(np.array([x, p0[1], z]) - q[:3]) - 250*v[:3] + [0, 0, 18]; d.xfrc_applied[b, 3:] = -60*np.sign(q[3])*(d.xmat[b].reshape(3, 3)@q[4:7]) - 1.0*(d.xmat[b].reshape(3, 3)@v[3:]); mj.mj_step(m, d)
assert np.isfinite(d.qpos).all(); check("lifted and shaken sideways for 3 s: pieces still inside", inside(), inside() == 320, "of 320")
m, d = scene(pans=2); [mj.mj_step(m, d) for _ in range(2500)]; dz = d.body("p1_third_pan").xpos[2] - d.body("p0_third_pan").xpos[2]; check("a second pan nests in the first", dz*1000, 0.005 < dz < 0.045, "mm higher"); json.dump(dict(mujoco=mj.__version__, results=R), open("tests.json", "w"), indent=1)
from pxr import Usd, UsdPhysics
s = Usd.Stage.Open("third_pan.usda"); n = sum(1 for p in s.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)); check("USD opens, collision shapes in it", n, n == len(pan.boxes()) + 1, "shapes"); R.append(dict(note="The USD was opened and counted, it was not run in Isaac Sim.")); json.dump(dict(mujoco=mj.__version__, results=R), open("tests.json", "w"), indent=1); sys.exit(not all(r.get("ok", True) for r in R))
