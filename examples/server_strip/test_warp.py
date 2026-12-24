"""python test_warp.py: the same file in MuJoCo Warp (pip install mujoco-warp), six servers in one batch, next to plain MuJoCo. Time step 1 ms. Writes tests_warp.json.
Servers 1 to 3: riser, fan and cage are lifted out with their release (the cage with its fan still in, so the fan's plug counts too).
Servers 4 to 6: the same three are pulled without it."""
import json, math, sys, time
import numpy as np, mujoco as mj, warp as wp, mujoco_warp as mjw
import server_strip as S
from test_server_strip import arm

DT, SPEED, UP, STEPS = 0.001, 40.0, 14.0, 600                         # s, mm/s, mm
PART, PULL = ("riser", "fan", "cage"), dict(riser=20.0, fan=60.0, cage=150.0)
RANGE, PLAY = dict(riser=(25, 35), fan=(11, 18), cage=(24, 32)), dict(riser=1.0, fan=2.5, cage=1.5)

x = S.mjcf(parts=PART, dt=DT)
for n in PART: x = arm(x, n)
m = mj.MjModel.from_xml_string(x); d0 = mj.MjData(m); mj.mj_forward(m, d0); N = 6
q_of, v_of = (lambda j: m.joint(j).qposadr[0]), (lambda j: m.joint(j).dofadr[0]); act = [m.actuator(f"hand_{n}_2").id for n in PART]
q0 = np.tile(d0.qpos, (N, 1)); eq = np.zeros((N, m.neq), bool); fq = np.zeros((N, m.nv))
for k, n in enumerate(PART): eq[k, m.equality("hand_" + n).id] = True
q0[2, [q_of("lever_r"), q_of("lever_l")]] = math.pi/2                 # server 3: levers up
fq[1, v_of("fan_latch")] = 0.36                                       # server 2: latch pinched with 10 N, 36 mm above its hinge


def drive(i):
    """What the hands and the plain pulls do at step i, for all six servers."""
    t = (i + 1)*DT; c = np.zeros((N, m.nu)); f = np.zeros((N, m.nbody, 6))
    for k, n in enumerate(PART):
        c[k, act[k]] = min(SPEED*(t - 0.08*(1 - math.exp(-t/0.08))), UP)/1000; b = m.body(n).id; F = np.array([0, 0, PULL[n]*min(1, t/0.2)])
        f[3 + k, b, :3] = F; f[3 + k, b, 3:] = np.cross(d0.site_xpos[m.site("grip_" + n).id] - d0.xipos[b], F)
    return c, f


def plain():
    top, rise = [], []
    for k in range(N):
        d = mj.MjData(m); d.qpos[:] = q0[k]; d.eq_active[:] = eq[k]; d.qfrc_applied[:] = fq[k]; best = 0.0
        for i in range(STEPS): c, f = drive(i); d.ctrl[:] = c[k]; d.xfrc_applied[:] = f[k]; mj.mj_step(m, d); best = max(best, float(d.actuator_force[act[k % 3]]))
        top.append(best); rise.append(1000*float(d.qpos[q_of(PART[k % 3]) + 2]) - S.CENTRE[PART[k % 3]][2])
    return top, rise


def warp():
    wm = mjw.put_model(m); w = mjw.put_data(m, d0, nworld=N, nconmax=300, njmax=1200); top = np.zeros(N)
    for a, v in (("qpos", q0), ("eq_active", eq), ("qfrc_applied", fq)): t = getattr(w, a); t.assign(v.astype(t.numpy().dtype))
    for i in range(STEPS):
        for t, v in zip((w.ctrl, w.xfrc_applied), drive(i)): t.assign(v.astype(np.float32))
        mjw.step(wm, w); f = w.actuator_force.numpy(); top = np.maximum(top, [f[k, act[k % 3]] for k in range(N)])
    q = w.qpos.numpy(); return top, [1000*float(q[k, q_of(PART[k % 3]) + 2]) - S.CENTRE[PART[k % 3]][2] for k in range(N)]


if __name__ == "__main__":
    (tp, rp), (tw, rw) = plain(), warp(); R = []
    for k, n in enumerate(PART): a, b = RANGE[n]; R.append(dict(test=f"{n} lifted out with its release: largest force", mujoco=round(tp[k], 1), warp=round(float(tw[k]), 1), unit="N", need=f"{a} to {b}, out, and within 5 % of each other", ok=bool(a <= tw[k] <= b and rw[k] > 10 and abs(tw[k]/tp[k] - 1) < 0.05)))
    for k, n in enumerate(PART): R.append(dict(test=f"{n} pulled with {PULL[n]:.0f} N without it: rises", mujoco=round(rp[3 + k], 2), warp=round(rw[3 + k], 2), unit="mm", need=f"< {PLAY[n]}", ok=bool(abs(rw[3 + k]) < PLAY[n])))
    for r in R: print("PASS" if r["ok"] else "FAIL", r["test"], "| MuJoCo", r["mujoco"], "| Warp", r["warp"], r["unit"], "| need", r["need"])
    print(f"{sum(r['ok'] for r in R)} of {len(R)} checks passed in MuJoCo Warp {mjw.__version__} on {wp.get_device()}, {N} servers in one batch")
    json.dump(dict(mujoco=mj.__version__, mujoco_warp=mjw.__version__, device=str(wp.get_device()), servers=N, time_step=DT, results=R), open("tests_warp.json", "w"), indent=1); sys.exit(not all(r["ok"] for r in R))
