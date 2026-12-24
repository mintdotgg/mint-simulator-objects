"""python test_warp.py: the same plug and socket in MuJoCo Warp (pip install mujoco-warp), ten sockets in one batch, next to plain MuJoCo. Writes tests_warp.json, exits 1 if a check fails.
In every world a soft hand (200 N/m, 10 N m/rad) pushes with another error. Time step 1 ms."""
import json, sys
import numpy as np, mujoco as mj, warp as wp, mujoco_warp as mjw
import uk_plug as U
from hand import Hand, X0, quat
DT, SPEED, REST = 0.001, 40.0, 0.12                                  # s, mm/s, s
WORLDS = [("no error", {}, 1), ("1 mm sideways", dict(y=1.0), 1), ("0.8 mm up", dict(z=0.8), 1), ("0.8 mm down", dict(z=-0.8), 1), ("rolled by 2 degrees", dict(roll=2.0), 1), ("top first by 3 degrees", dict(pitch=3.0), 1), ("turned sideways by 3 degrees", dict(yaw=3.0), 1),
          ("2.2 mm sideways", dict(y=2.2), 0), ("2 mm up", dict(z=2.0), 0), ("rolled by 7 degrees", dict(roll=7.0), 0)]
N = len(WORLDS); s0 = Hand(dt=DT); m, d0 = s0.m, s0.d; hand, plug, line = m.body("hand").id, m.body("plug").id, m.joint("hand").qposadr[0]; T = (3.0 - X0)/SPEED; STEPS = int(round((T + REST)/DT))
ctrl = lambda i: (X0 + (3.0 - X0)*min(1.0, (i + 1)*DT/T))/1e3; left = lambda x, R: U.left_mm(np.asarray(x)*1e3, np.asarray(R).reshape(3, 3))


def place(e): return np.array([0, e.get("y", 0)/1e3, e.get("z", 0)/1e3]), np.array(quat(e.get("roll", 0), e.get("pitch", 0), e.get("yaw", 0)))


def plain():
    out = []
    for _, e, _ in WORLDS:
        m.body_pos[hand], m.body_quat[hand] = place(e); d = mj.MjData(m); d.qpos[line] = X0/1e3; top = 0.0; mj.mj_forward(m, d)
        for i in range(STEPS):
            d.ctrl[0] = ctrl(i); mj.mj_step(m, d)
            if d.xpos[plug][0] < -0.0001: top = max(top, float(d.actuator_force[0]))
        out.append((left(d.xpos[plug], d.xmat[plug]), top))
    m.body_pos[hand], m.body_quat[hand] = place({}); return out


def warp():
    wm = mjw.put_model(m); w = mjw.put_data(m, d0, nworld=N, nconmax=80, njmax=400); P = np.tile(m.body_pos, (N, 1, 1)); Q = np.tile(m.body_quat, (N, 1, 1))
    for k, (_, e, _) in enumerate(WORLDS): P[k, hand], Q[k, hand] = place(e)
    wm.body_pos, wm.body_quat = wp.array(P.astype(np.float32), dtype=wp.vec3), wp.array(Q.astype(np.float32), dtype=wp.quat)          # every world its own place of the hand
    top = np.zeros(N)
    for i in range(STEPS):
        w.ctrl.assign(np.full((N, m.nu), ctrl(i), np.float32)); mjw.step(wm, w); x = w.xpos.numpy()[:, plug, 0]; f = w.actuator_force.numpy()[:, 0]; top = np.where(x < -0.0001, np.maximum(top, f), top)
    x, q = w.xpos.numpy(), w.xquat.numpy(); R = np.zeros((N, 9))
    for k in range(N): mj.mju_quat2Mat(R[k], q[k, plug].astype(float))
    return [(left(x[k, plug], R[k]), float(top[k])) for k in range(N)]


if __name__ == "__main__":
    a, b = plain(), warp(); R = []
    for (n, _, goes), (l, f), (L, F) in zip(WORLDS, a, b):
        ok = (l < 0.5 and L < 0.5 and abs(F/f - 1) < 0.1) if goes else (l > 15 and L > 15); R.append(dict(test=n, mujoco_mm_left=round(l, 2), warp_mm_left=round(L, 2), mujoco_push_N=round(f, 1), warp_push_N=round(F, 1), need="both in, push within 10 %" if goes else "both stay out", ok=bool(ok)))
        print("PASS" if ok else "FAIL", n, f"| MuJoCo {l:.2f} mm left, {f:.1f} N | Warp {L:.2f} mm left, {F:.1f} N | need", R[-1]["need"], flush=True)
    print(f"{sum(r['ok'] for r in R)} of {N} passed in MuJoCo Warp {mjw.__version__} on {wp.get_device()}, {N} sockets in one batch")
    json.dump(dict(mujoco=mj.__version__, mujoco_warp=mjw.__version__, device=str(wp.get_device()), worlds=N, time_step=DT, results=R), open("tests_warp.json", "w"), indent=1); sys.exit(not all(r["ok"] for r in R))
