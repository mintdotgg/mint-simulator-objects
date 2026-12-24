"""python test_tableware.py: how far the collision shapes are from the true surface, and whether bowl and mug behave as hollow things. Writes tests_tableware.json."""
import json, math, sys, warnings
import numpy as np, trimesh, mujoco as mj
from build import B, M, bowl_curve, bowl_mesh, bowl_shapes, mug_mesh, mug_shapes, handle_line
R = []; warnings.filterwarnings("ignore")                       # MuJoCo reports each time that the scene's own settings win over the file's


def check(name, v, ok, unit="", need=""): R.append(dict(test=name, value=round(float(v), 4), unit=unit, need=need, ok=bool(ok))); print("PASS" if ok else "FAIL", name, "|", round(float(v), 4), unit, "| need", need, flush=True)
def note(name, v, unit=""): R.append(dict(measured=name, value=v, unit=unit)); print("MEASURED", name, "|", v, unit, flush=True)


def depth(shapes, P):
    """Signed distance of points to the union of the shapes, negative inside."""
    best = np.full(len(P), 9e9)
    for k, s, p, Rm in shapes:
        q = (P - p)@Rm
        if k == "box": d = np.abs(q) - np.array(s); v = np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(1), 0)
        elif k == "cylinder": d = np.c_[np.hypot(q[:, 0], q[:, 1]) - s[0], np.abs(q[:, 2]) - s[1]]; v = np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(1), 0)
        else: v = np.linalg.norm(q - np.c_[0*q[:, 0], 0*q[:, 0], np.clip(q[:, 2], -s[1], s[1])], axis=1) - s[0]
        best = np.minimum(best, v)
    return best


rng = np.random.default_rng(0)
for name, meshes, shapes in (("bowl", [bowl_mesh()], bowl_shapes()), ("mug", list(mug_mesh()), mug_shapes())):
    P = np.vstack([trimesh.sample.sample_surface(m, 120000, seed=1)[0] for m in meshes])
    if name == "mug": rad = np.hypot(P[:, 0], P[:, 1]); tube = np.r_[np.zeros(120000, bool), np.ones(120000, bool)]; P = P[~(tube & (rad < M["r"] + 0.0002))]; line = handle_line(400); P = P[~((np.abs(np.hypot(P[:, 0], P[:, 1]) - M["r"]) < 0.0002) & (np.array([np.linalg.norm(line - q, axis=1).min() for q in P]) < M["tube"] + 0.0004))]
    d = np.abs(depth(shapes, P))*1000; check(f"{name}: collision surface against the true one, the worst of {len(P):,} points", d.max(), d.max() < 0.6, "mm", "< 0.6"); note(f"{name}: average distance", round(float(d.mean()), 3), "mm")


def world():
    s = mj.MjSpec(); s.option.timestep = 0.002; s.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST; s.option.cone = mj.mjtCone.mjCONE_ELLIPTIC; s.option.impratio = 10
    s.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_PLANE, size=[1, 1, .1], friction=[0.6, .005, .0001], solref=[0.004, 1]); return s


def put(s, name, pos, q=(1, 0, 0, 0)):
    c = mj.MjSpec.from_file(f"{name}/{name}.xml")
    for k in ("timestep", "integrator", "cone", "impratio", "noslip_iterations"): setattr(c.option, k, getattr(s.option, k))
    return s.worldbody.add_frame(pos=pos, quat=q).attach_body(c.worldbody.first_body(), "", "")
def ball(s, name, pos, r=0.005, rho=2500): b = s.worldbody.add_body(name=name, pos=pos); b.add_freejoint(); b.add_geom(type=mj.mjtGeom.mjGEOM_SPHERE, size=[r, 0, 0], density=rho, friction=[0.4, .002, .0001], solref=[0.004, 1], condim=4)
def sim(s): m = s.compile(); d = mj.MjData(m); mj.mj_forward(m, d); return m, d
def run(m, d, t):
    for _ in range(int(round(t/m.opt.timestep))): mj.mj_step(m, d)
    assert np.isfinite(d.qpos).all()


# each on its own on a table
for name in ("bowl", "mug"):
    s = world(); put(s, name, [0, 0, 0.0005]); m, d = sim(s); run(m, d, 2); q0 = d.qpos.copy(); run(m, d, 5); w = d.qpos[3:7]; tilt = math.degrees(2*math.asin(min(1, math.hypot(w[1], w[2])))); check(f"the {name} stands level", tilt, tilt < 0.1, "degrees", "< 0.1"); check(f"the {name} stands on its foot", d.qpos[2]*1000, abs(d.qpos[2]) < 1e-4, "mm above the table", "within 0.1"); check(f"the {name} stands still for 5 s", np.abs(d.qpos - q0).max()*1000, np.abs(d.qpos - q0).max() < 1e-4, "mm or mrad", "< 0.1")
# a marble let go at the rim
s = world(); put(s, "bowl", [0, 0, 0.0002]); ball(s, "marble", [0.066, 0, 0.066]); m, d = sim(s); run(m, d, 6); p = d.body("marble").xpos; check("a marble let go at the rim ends on the floor of the bowl", (p[2] - B["t"] - 0.005)*1000, abs(p[2] - B["t"] - 0.005) < 6e-4 and np.hypot(*p[:2]) < B["foot"] + 0.004, "mm above it", "within 0.6")
# a ring of balls in both, none gets out through the wall
s = world(); put(s, "bowl", [0, 0, 0.0002]); [ball(s, f"b{i}", [0.03*math.cos(i*2.4)*(i % 5)/4, 0.03*math.sin(i*2.4)*(i % 5)/4, 0.03 + 0.011*(i//5)], 0.0055) for i in range(40)]; m, d = sim(s); run(m, d, 3); n = sum(np.hypot(*(d.body(f"b{i}").xpos[:2] - d.body("bowl").xpos[:2])) < B["rim"] and d.body(f"b{i}").xpos[2] > 0.005 for i in range(40)); check("forty balls stay in the bowl", n, n == 40, "of 40", "40")
s = world(); put(s, "mug", [0, 0, 0.0002]); [ball(s, f"b{i}", [0.014*math.cos(i*2.4), 0.014*math.sin(i*2.4), 0.02 + 0.006*i], 0.0055) for i in range(40)]; m, d = sim(s); run(m, d, 4); n = sum(np.hypot(*(d.body(f"b{i}").xpos[:2] - d.body("mug").xpos[:2])) < M["r"] and d.body(f"b{i}").xpos[2] > 0.006 for i in range(40)); check("forty balls stay in the mug", n, n == 40, "of 40", "40")
# hung on a hook by its handle: the hole in the handle is a real hole
s = world(); zt = M["z"][1] - M["tube"] - 0.0042; s.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_CAPSULE, fromto=[M["r"] + 0.012, -0.05, 0.30 + zt, M["r"] + 0.012, 0.05, 0.30 + zt], size=[0.004, 0, 0], friction=[0.4, .005, .0001], solref=[0.004, 1]); put(s, "mug", [0, 0, 0.30]); m, d = sim(s); run(m, d, 8); z = float(d.body("mug").xpos[2]); check("the mug hangs on a hook by its handle", z*1000, z > 0.2, "mm above the floor", "> 200")

json.dump(R, open("tests_tableware.json", "w"), indent=1); bad = [r for r in R if r.get("ok") is False]; print(f"{sum('ok' in r for r in R) - len(bad)} of {sum('ok' in r for r in R)} checks pass, MuJoCo {mj.__version__}"); sys.exit(1 if bad else 0)
