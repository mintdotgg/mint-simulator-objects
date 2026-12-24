"""python test_latch.py <RBQ checkout>: their complete scene with the robot, before and after add_latch.py. Pulls and pushes at the lever, square to the leaf. Writes tests.json."""
import json, math, os, sys, numpy as np, mujoco as mj, add_latch
C = os.path.join(sys.argv[1], "resources/model/RB1/configs"); src = os.path.join(C, "environment_arm_lever.xml"); dst = os.path.join(C, "environment_arm_latch.xml"); open(dst, "w", encoding="utf-8").write(add_latch.patch(open(src, encoding="utf-8").read())); R = []


def run(path, F, lever=0.0, sec=2.0, robot=False):
    """Largest swing of the leaf in degrees. lever: the angle a hand holds the lever at (degrees)."""
    m = mj.MjModel.from_xml_path(path); d = mj.MjData(m); mj.mj_forward(m, d); h, l, b = m.joint("hinge0"), m.joint("lever_joint"), m.body("knob_link").id; n = int(1/m.opt.timestep); q0 = d.qpos.copy(); top = 0.0; tq = 0.0
    robo = [i for i in range(m.njnt) if m.joint(i).name not in ("hinge0", "lever_joint", "latch_joint")]
    for k in range(int((0.6 + sec)*n)):
        for i in robo:                                               # the robot is held where it stands, it only has to be there
            a, v = m.jnt_qposadr[i], m.jnt_dofadr[i]; free = m.jnt_type[i] == 0; d.qpos[a:a + (7 if free else 1)] = q0[a:a + (7 if free else 1)]; d.qvel[v:v + (6 if free else 1)] = 0
        d.qfrc_applied[:] = 0
        if lever: tq = float(np.clip(20*(math.radians(lever) - d.qpos[l.qposadr[0]]) - 0.5*d.qvel[l.dofadr[0]], -8, 8)); d.qfrc_applied[l.dofadr[0]] = tq
        if d.time > 0.6:
            p = d.xpos[b]; t = np.cross(d.xaxis[h.id], p - d.xanchor[h.id]); t /= np.linalg.norm(t); f = np.zeros(m.nv); mj.mj_applyFT(m, d, F*t, np.zeros(3), p.copy(), m.jnt_bodyid[h.id], f); d.qfrc_applied += f
        mj.mj_step(m, d); top = max(top, abs(math.degrees(d.qpos[h.qposadr[0]])))
        assert np.isfinite(d.qpos).all()
    return round(top, 2)


def check(name, v, ok): R.append(dict(test=name, degrees=v, ok=bool(ok))); print("PASS" if ok else "FAIL", name, v, "deg", flush=True)
for F in (5, -5): v = run(src, F); R.append(dict(measured=f"original file, {F} N, lever untouched", degrees=v)); print("ORIGINAL", F, "N, lever untouched:", v, "deg")
for F in (5, -5, 60, -60, 200, -200): v = run(dst, F); check(f"with latch, {F} N, lever untouched: stays shut", v, v < 1)
for a in (45, -45): v = run(dst, 5, a); check(f"with latch, 5 N, lever held at {a} degrees: opens", v, v > 45)
v = run(dst, 60, 20); check("with latch, 60 N, lever only at 20 degrees: stays shut", v, v < 1)
json.dump(dict(mujoco=mj.__version__, results=R), open("tests.json", "w"), indent=1); sys.exit(not all(r.get("ok", True) for r in R))
