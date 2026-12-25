"""python test_ycb_hollow.py: tests mug.xml and bowl.xml in MuJoCo with the simulator settings of the OATH paper (step 1/120 s, elliptic cone, impratio 10, condim 4, solref 15 ms, margin 0). Writes tests.json, ends with 1 on a failure."""
import json, math, sys
import numpy as np, mujoco as mj
from shape import Body
from ycb_hollow import shapes, TOL
from measure import measure
import compare as C

G, B = mj.mjtGeom, {n: Body(n) for n in ("mug", "bowl")}; out, bad = [], 0
P = lambda b, *q: b.to_scan(np.array([q], float))[0] / 1000                             # a point of the local frame (mm) in the scan frame (m)


def check(name, value, need, ok, unit=""):
    global bad; bad += not ok; out.append(dict(test=name, value=value, unit=unit, need=need, ok=bool(ok))); print("PASS" if ok else "FAIL", name, value, unit, "| need", need, flush=True)


def scene(name, floor=True, iters=20):
    s = mj.MjSpec.from_file(name + ".xml"); s.option.timestep = 1 / 120; s.option.iterations = iters; s.option.ls_iterations = 30; b = B[name]; low = b.to_scan(np.c_[b.poly[:, 0], 0 * b.poly[:, 0], b.poly[:, 1]])[:, 2].min() / 1000
    if floor: s.worldbody.add_geom(name="floor", type=G.mjGEOM_PLANE, size=[1, 1, 0.1], pos=[0, 0, low - 0.0005])
    return s


def body(d, m, name): i = m.body(name).id; return d.xpos[i].copy(), d.xmat[i].reshape(3, 3).copy()


def stands(name):
    m = scene(name).compile(); d = mj.MjData(m)
    for _ in range(120): mj.mj_step(m, d)
    p, R = body(d, m, name)
    for _ in range(480): mj.mj_step(m, d)
    q, S = body(d, m, name); w = 1000 * float(np.linalg.norm(q - p)); a = math.degrees(math.acos(min(1.0, (np.trace(R.T @ S) - 1) / 2))); check(f"{name}: stands still for 4 s", f"{w:.3f} mm, {a:.3f} deg", "under 0.1 mm and 0.1 deg", w < 0.1 and a < 0.1)


def ball(name, r=10.0):
    b = B[name]; ok, h = 0, []
    for k in range(8):
        a = 2 * math.pi * k / 8; s = scene(name); x = s.worldbody.add_body(name="ball", pos=P(b, 0.55 * (b.mid[-1, 0] - r) * math.cos(a), 0.55 * (b.mid[-1, 0] - r) * math.sin(a), b.mid[-1, 1] + r + 15)); x.add_freejoint(); x.add_geom(type=G.mjGEOM_SPHERE, size=[r / 1000, 0, 0], mass=0.02)
        m = s.compile(); d = mj.MjData(m)
        for _ in range(720): mj.mj_step(m, d)
        p, R = body(d, m, name); q = b.to_local((R.T @ (body(d, m, "ball")[0] - p) * 1000)[None])[0]; f = float(b.sdf(q[None])[0]) - r; h.append(f); ok += abs(f) < 0.7 and q[2] < 25
    check(f"{name}: a ball of 20 mm dropped in at 8 places rolls to its floor", f"{ok} of 8, gap to the true surface {min(h):.2f} to {max(h):.2f} mm", "8 of 8, within 0.7 mm", ok == 8)


def finger(name="mug"):
    b = B[name]; best = 0.0
    for r in np.arange(6.0, 14.0, 0.25):
        for x in np.arange(46.0, 58.0, 0.5):
            for z in (32.0, 40.0, 48.0):
                s = scene(name, floor=False); f = s.worldbody.add_body(pos=[0, 0, 0]); f.add_freejoint(); q = np.zeros(4); mj.mju_mat2Quat(q, (b.R @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.0]])).ravel()); f.add_geom(type=G.mjGEOM_CAPSULE, size=[r / 1000, 0.03, 0], pos=P(b, x, 0, z), quat=q, mass=0.01); m = s.compile(); d = mj.MjData(m); mj.mj_fwdPosition(m, d)
                if d.ncon == 0: best = max(best, 2 * r); break
            if best >= 2 * r: break
        if best < 2 * r: break
    q = np.array([(x, 0, z) for x in np.arange(44, 62, 0.25) for z in np.arange(18, 62, 0.5)], float); true = 2 * float(b.sdf(q).max()); check("mug: thickest finger that fits through the handle without a touch", best, f"within 0.8 mm of the true opening, {true:.1f} mm", abs(best - true) < 0.8, "mm")


def hangs():
    b = B["mug"]; r = 5.0; s = scene("mug", floor=False); z = 61.5 - r; q = np.zeros(4); mj.mju_mat2Quat(q, (b.R @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.0]])).ravel()); s.worldbody.add_geom(name="rod", type=G.mjGEOM_CAPSULE, size=[r / 1000, 0.08, 0], pos=P(b, 50, 0, z - 1.5), quat=q)
    m = s.compile(); d = mj.MjData(m); m.dof_damping[3:] = 2e-5
    for _ in range(1200): mj.mj_step(m, d)
    p, R = body(d, m, "mug"); v = float(np.linalg.norm(d.qvel[:3])); deep = max([-d.contact[i].dist for i in range(d.ncon)] + [0]) * 1000; check("mug: hangs by its handle on a rod of 10 mm for 10 s", f"moved {1000 * np.linalg.norm(p):.0f} mm, still touching {d.ncon > 0}, deepest contact {deep:.2f} mm", "still on the rod, contact under 1 mm deep", d.ncon > 0 and np.linalg.norm(p) < 0.12 and deep < 1.0)


def grasp(name, z, force=12.0, seeds=5):
    """a gripper: one tip of 20 mm inside, fixed to the hand; a jaw with two tips of 16 mm outside, 13 mm above and below it along the wall, pressed on by a force; lift 100 mm in 1.5 s, hold 3.5 s"""
    b = B[name]; slip, tilt, held = 0.0, 0.0, 0
    for k in range(seeds):
        rng = np.random.default_rng(k); a = math.pi + rng.uniform(-0.6, 0.6); s = scene(name); i = int(np.argmin(np.abs(b.mid[:, 1] - z) + 50 * (b.u < 40))); e = np.array([math.cos(a), math.sin(a), 0]); up = np.array([0, 0, 1.0]); at = lambda q, g: b.to_scan((b.mid[q, 0] * e + b.mid[q, 1] * up + g * (b.nor[q][0] * e + b.nor[q][1] * up))[None])[0] / 1000
        u = b.R @ (b.nor[i][0] * e + b.nor[i][1] * up); hand = s.worldbody.add_body(name="hand"); hand.add_joint(name="lift", type=mj.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1], damping=50); tip = dict(type=G.mjGEOM_SPHERE, friction=[1.0, 0.005, 0.0001], condim=4)
        hand.add_geom(size=[0.010, 0, 0], pos=at(i, 10.2), mass=1.0, **tip); jaw = hand.add_body(name="jaw"); jaw.add_joint(name="jaw", type=mj.mjtJoint.mjJNT_SLIDE, axis=list(u), damping=20)
        for off in (-13, 13): jaw.add_geom(size=[0.008, 0, 0], pos=at(int(np.argmin(np.abs(b.u - (b.u[i] + off)))), -9.5), mass=0.15, **tip)
        s.add_actuator(name="lift", trntype=mj.mjtTrn.mjTRN_JOINT, target="lift", gainprm=[8000] + [0] * 9, biastype=mj.mjtBias.mjBIAS_AFFINE, biasprm=[0, -8000, -400] + [0] * 7); s.add_actuator(name="jaw", trntype=mj.mjtTrn.mjTRN_JOINT, target="jaw", gainprm=[force] + [0] * 9)
        m = s.compile(); d = mj.MjData(m); d.ctrl[1] = 1.0; h = lambda: d.qpos[m.joint("lift").qposadr[0]]
        for j in range(720):
            d.ctrl[0] = 0.1 * min(1.0, max(0.0, (j - 120) / 180)); mj.mj_step(m, d)
            if j == 119: p0, R0 = body(d, m, name); h0 = h()
        p, R = body(d, m, name); w = 1000 * (p - p0) - [0, 0, 1000 * (h() - h0)]; t = math.degrees(math.acos(min(1.0, (np.trace(R0.T @ R) - 1) / 2))); slip = max(slip, abs(float((R @ at(i, 0) - R0 @ at(i, 0)) @ up * 1000 + w[2]))); tilt = max(tilt, t); floor = any("floor" in (m.geom(d.contact[c].geom1).name, m.geom(d.contact[c].geom2).name) for c in range(d.ncon)); held += h() > 0.09 and d.ncon > 1 and not floor and abs(float((R @ at(i, 0) - R0 @ at(i, 0)) @ up * 1000 + w[2])) < 3
    check(f"{name}: a gripper with one tip inside and two outside ({force:g} N) lifts it 100 mm and holds it 3.5 s", f"{held} of {seeds} grasps, moved in the grip at most {slip:.2f} mm, tipped {tilt:.1f} deg", f"{seeds} of {seeds}, under 3 mm", held == seeds)


def press(name, force=10.0, n=60, mass=0.2):
    """can a fingertip be pushed through the thin wall? mass: what a finger with its gear feels like at the tip; with these soft contacts a tip of 20 g would sink through anything"""
    b = B[name]; Q, w, reg = C.places(b, 400, seed=9); Q, w = Q[:n], w[:n]; m, _, _ = C.model(name, "ours", "", b); m.body_mass[1] = mass; m.body_inertia[1] *= 10; d = mj.MjData(m); mj.mj_setConst(m, d); through, deep = 0, 0.0; worst = None
    for q, u in zip(Q, w):
        mj.mj_resetData(m, d); d.qpos[:] = b.to_scan((q + C.R * u)[None])[0] / 1000; f = -(b.R @ u) * force
        for k in range(120):
            d.qfrc_applied[:] = f - 8.0 * d.qvel; mj.mj_step(m, d)
            if k % 3 == 0:
                x = b.to_local(1000 * d.qpos[None])[0]; h = C.R - float(b.sdf(x[None])[0])                       # how deep the ball's skin is under the true surface, all the way
                if k > 40 and h > deep: deep, worst = h, (np.round(q, 1).tolist(), np.round(u, 2).tolist(), np.round(x, 1).tolist(), k)
        through += h > C.R - 1
    check(f"{name}: a fingertip pushed on with {force:g} N for 1 s at {n} places does not pass through the wall", f"{through} went through, deepest {deep:.2f} mm", "none, under 3 mm deep once it has settled", through == 0 and deep < 3); print("     deepest: place, direction, ball at, step:", worst)


def shape_of(name):
    r, _ = measure(name); c = r["collision_to_true"]; check(f"{name}: collision surface against the true one ({r['shapes']} shapes)", f"mean {c['mean']}, sticks out {c['sticks_out']}, lies inside {c['lies_inside']} mm", "mean under 0.25, worst under 0.7 mm", c["mean"] < 0.25 and max(c["sticks_out"], c["lies_inside"]) < 0.7)


def contacts(name):
    b = B[name]; Q, w, _ = C.places(b); m, _, _ = C.model(name, "ours", "", b); f, h, z = (int(C.touches(m, b, Q, w, g).sum()) for g in (1.0, 0.5, -0.5)); check(f"{name}: touches reported at 1,000 places with the fingertip 1 mm away, 0.5 mm away, 0.5 mm deep", f"{f}, {h}, {z}", "0, under 20, 1000", f == 0 and h < 20 and z == 1000)


def weight(name):
    m = mj.MjModel.from_xml_path(name + ".xml"); i = m.body(name).id; I = np.sort(m.body_inertia[i]); b = B[name]; c = b.to_local(1000 * m.body_ipos[i][None])[0]; ok = abs(m.body_mass[i] - b.mass) < 1e-9 and I[0] + I[1] > I[2]; check(f"{name}: mass, centre of mass above the floor and off the axis", f"{1000 * m.body_mass[i]:.0f} g, {c[2]:.1f} mm, {np.hypot(*c[:2]):.1f} mm", "the published mass, a possible inertia", ok)


def openusd(name):
    from pxr import Usd, UsdGeom, UsdPhysics
    s = Usd.Stage.Open(name + ".usda"); m = mj.MjModel.from_xml_path(name + ".xml"); d = mj.MjData(m); mj.mj_forward(m, d); X = UsdGeom.XformCache(); k = [p for p in s.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)]; g = [i for i in range(m.ngeom) if m.geom_group[i] == 3]
    e = max(np.abs(np.array(X.GetLocalToWorldTransform(p).ExtractTranslation()) - d.geom_xpos[i]).max() for p, i in zip(k, g)); a = UsdPhysics.MassAPI(s.GetDefaultPrim()); check(f"{name}: OpenUSD file has the same shapes in the same places", f"{len(k)} of {len(g)}, {1000 * e:.4f} mm apart, {1000 * a.GetMassAttr().Get():.0f} g", "all, under 0.001 mm", len(k) == len(g) and e < 1e-6 and abs(a.GetMassAttr().Get() - B[name].mass) < 1e-6)


if __name__ == "__main__":
    for n in ("mug", "bowl"): shape_of(n); contacts(n); weight(n); stands(n); ball(n); press(n); openusd(n)
    finger(); hangs(); grasp("mug", 55.0); grasp("bowl", 38.0)
    json.dump(dict(mujoco=mj.__version__, tolerance_mm=TOL, tests=out), open("tests.json", "w"), indent=1); print(f"{len(out) - bad} of {len(out)}"); sys.exit(bad > 0)
