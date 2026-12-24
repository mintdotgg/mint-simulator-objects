"""rig.py: a test bench for the cable management arm: pulls, pushes and turns parts with stated forces, as a spring balance or a finger would. CC0 1.0 (public domain)."""
import math
import numpy as np, mujoco as mj
import cable_arm as ca, success as su


class Rig:
    def __init__(s, state=None, settle=0.4, **k):
        s.m = mj.MjModel.from_xml_string(ca.mjcf(**k)); s.d = mj.MjData(s.m); s.dt = s.m.opt.timestep; s.weight = 9.81*sum(s.m.body(n).mass[0] for n in su.ARM); ca.put(s.m, s.d, **(state or {})); s.run(settle)

    def body(s, n): return s.m.body(n).id
    def q(s, n): return float(s.d.qpos[s.m.joint(n).qposadr[0]])
    def S(s): return su.from_mujoco(s.m, s.d)
    def clip(s, side): return su.clip_state(s.S(), side)

    def speed(s, body):
        """Turning and moving speed of a part about its own frame, in world axes."""
        v = np.zeros(6); mj.mj_objectVelocity(s.m, s.d, mj.mjtObj.mjOBJ_BODY, s.body(body), v, 0); return v[:3], v[3:]

    def at(s, body, xyz):
        """Where a point of a part is now, mm; xyz is where it is when everything is fitted."""
        b = s.body(body); return (s.d.xpos[b] + s.d.xmat[b].reshape(3, 3)@((np.array(xyz, float) - su.ORIGIN[body])/1e3))*1e3

    def moving(s, body, xyz): w, v = s.speed(body); return v + np.cross(w, s.at(body, xyz)/1e3 - s.d.xpos[s.body(body)])      # speed of a point of a part, m/s

    def force(s, body, F, xyz, T=(0, 0, 0)):
        b = s.body(body); p = s.at(body, xyz)/1e3; s.d.xfrc_applied[b, :3] += F; s.d.xfrc_applied[b, 3:] += np.cross(p - s.d.xipos[b], F) + np.array(T, float)

    def carry(s, z=80.0, y=None, yaw=0.0):
        """Soft hands under the inner basket: they carry the weight, keep height, side position and heading (3 N/mm), and leave x free."""
        y = ca.ELBOW[1] if y is None else y; b = s.body("inner_basket"); R = s.d.xmat[b].reshape(3, 3); w, v = s.speed("inner_basket"); p = s.d.xpos[b]*1e3
        s.d.xfrc_applied[b, :3] += [-5*v[0], 3.0*(y - p[1]) - 60*v[1], 3.0*(z - p[2]) - 60*v[2] + s.weight]; s.d.xfrc_applied[b, 3:] += [-40*R[2, 1] - 1.5*w[0], 40*R[2, 0] - 1.5*w[1], -40*(math.atan2(R[1, 0], R[0, 0]) - yaw) - 1.5*w[2]]

    def step(s): mj.mj_step(s.m, s.d); s.d.xfrc_applied[:] = 0
    def run(s, sec):
        for _ in range(int(sec/s.dt)): s.step()


HOME = dict(inner=("inner_basket", ca.INNER_PIVOT, ca.INNER_STOP, ca.INNER_Y), outer=("outer_basket", ca.OUTER_PIVOT, ca.OUTER_STOP, ca.OUTER_Y))


def push_on(side, back=34.0, speed=20.0, off_y=0.0, off_z=0.0, stop_short=None, **k):
    """Pushes one clip onto its tab through its basket at 20 mm/s and reads the force through a 10 ms filter. inner: the arm hangs in soft hands, its outer arm 15 degrees open.
    outer: the inner clip is on, the outer arm is swung shut about the elbow. Returns the rig, the curve (mm before home, N) and the clip's state."""
    s = Rig(dict(elbow_xy=(ca.ELBOW[0] - back, ca.ELBOW[1] + off_y), z=80 + off_z, open_deg=15, stop_deg=90) if side == "inner" else dict(open_deg=math.degrees(back/423)), settle=0.0, **k); body, piv, stop, y = HOME[side]; at = (*piv, 80); x0 = s.at(body, at)[0]; F = 0.0; C = []; end = back + 1.5 if stop_short is None else back - stop_short; n = int(end/speed/s.dt)
    for i in range(n + int(0.35/s.dt)):
        go = i < n; w = x0 + min(i*s.dt*speed, end); f = float(np.clip(30*(w - s.at(body, at)[0]) - 80*(s.moving(body, at)[0] - (speed/1e3 if go else 0)), -160, 160)); F += 0.02*(f - F)
        if side == "inner": s.carry(80 + off_z, ca.ELBOW[1] + off_y)
        s.force(body, np.array([f, 0, 0]), at); s.step()
        if i % 25 == 0: C.append((s.clip(side)[0]["front_mm"], F))
    return s, np.array(C), s.clip(side)


def pull(s, side, F, sec=0.5):
    """Pulls the basket at its clip's hinge with the force vector F (N), raised over the first third. Returns how far the clip came off its stop face, mm."""
    body, piv, *_ = HOME[side]; n = int(sec/s.dt)
    for i in range(n):
        s.force(body, np.array(F, float)*min(1, 3*i/n), (*piv, 80)); s.step()
        if i % 100 == 0 and s.clip(side)[0]["front_mm"] > 15: break
    return s.clip(side)[0]["front_mm"]


def press_tab(s, side, F, pull_x=0.0, sec=0.4):
    """A finger presses the clip's yellow tab down with F (N) while the basket is pulled out with pull_x (N). Returns the height of the catch's tip over the tab, mm."""
    stop, y = HOME[side][2:]; body, piv, *_ = HOME[side]; n = int(sec/s.dt)
    for i in range(n):
        s.force(side + "_catch", np.array([0, 0, -F*min(1, 4*i/n)]), (stop - 41, y, ca.TAB_TOP + 10)); s.force(body, np.array([pull_x, 0, 0]), (*piv, 80)); s.step()
        if i % 100 == 0 and s.clip(side)[0]["front_mm"] > 25: break
    base = "server" if side == "inner" else "rack"; return su.point(s.S(), side + "_catch", base, (stop + ca.CATCH_FACE, y, ca.TAB_TOP + ca.CATCH_LOW))[2] - ca.TAB_TOP
