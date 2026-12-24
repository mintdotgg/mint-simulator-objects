"""hands.py: hands for busway_joint. They push parts with a limited force and read that force like a gauge. Used by the test and the picture; a good start for your own tries.

    s = Sim(dict(z=0.8, pitch=0.3), parts=("top", "ab"), top_x=-110)     # section B hangs 0.8 mm too high and tilted by 0.3 degrees
    s.slide("top"); s.screws("top", 6.8); s.lift("ab"); s.seat("ab"); print(s.left("ab")[0], s.off())"""
import numpy as np, mujoco as mj
import busway_joint as b

PUSH = 150.0        # N, the most a hand pushes a coupler along the rails
PRESS = 2500.0      # N, the most a connector half is pressed


class Sim:
    def __init__(s, offset=None, settle=0.03, **k):
        s.m = mj.MjModel.from_xml_string(b.mjcf(offset, **dict(dict(held=False), **k))); s.d = mj.MjData(s.m); mj.mj_forward(s.m, s.d); s.dt = s.m.opt.timestep; s.hold = {}; s.lever = None; s.pull = 0.0
        s.id = {n: i for n in ("A", "B", "top", "bottom", "ab", "cn", "tool", "lever") if (i := mj.mj_name2id(s.m, mj.mjtObj.mjOBJ_BODY, n)) >= 0}; s.F = np.zeros(3)
        s.corner = [(s.m.site(f"A_end_{n}_{c}").id, s.m.site(f"B_end_{n}_{c}").id) for c in ("lo", "hi") for n in "lr"]
        for n in ("ab", "cn", "tool"):
            if n in s.id: s.grab(n)
        s.run(settle)

    # ---- the hands
    def grab(s, n, k=(20, 20, 20), kr=40.0, fmax=(1e9, 1e9, 1e9), carry=True):
        """A hand takes part n where it is. k: stiffness in N/mm along x, y, z; kr in N m/rad; fmax in N; carry: the hand carries the weight."""
        i = s.id[n]; k = np.array(k, float)*1e3
        s.hold[n] = dict(at=s.d.xipos[i].copy(), R=s.d.xmat[i].reshape(3, 3).copy(), k=k, c=1.4*np.sqrt(k*s.m.body_mass[i]), kr=kr, cr=1.4*np.sqrt(kr*s.m.body_inertia[i].min()), fmax=np.array(fmax, float), pair=False, carry=carry, f=np.zeros(3))

    def soften(s, n, k=None, kr=None, fmax=None, pair=None):
        h = s.hold[n]; i = s.id[n]
        if k is not None: h["k"] = np.array(k, float)*1e3; h["c"] = 1.4*np.sqrt(h["k"]*s.m.body_mass[i])
        if kr is not None: h["kr"] = kr; h["cr"] = 1.4*np.sqrt(kr*s.m.body_inertia[i].min())
        if fmax is not None: h["fmax"] = np.array(fmax, float)
        if pair is not None: h["pair"] = pair

    def let_go(s, n): s.hold.pop(n, None)

    def cut(s, *hangers):                                                  # takes hangers away, e.g. "hanger_B1"
        for n in hangers: s.d.eq_active[s.m.equality(n).id] = 0

    def grip(s): s.d.eq_active[s.m.equality("grip_B").id] = 1              # holds section B stiffly where it is

    def step(s):
        m, d = s.m, s.d; mj.mj_step1(m, d); d.qfrc_applied[:] = 0; d.xfrc_applied[:] = 0
        for n, h in s.hold.items():
            i = s.id[n]; w = d.cvel[i, :3]; v = d.cvel[i, 3:]
            if n == "tool": v = v + np.cross(w, d.xipos[i] - d.subtree_com[i])
            f = h["k"]*(h["at"] - d.xipos[i]) - h["c"]*v; f = np.minimum(np.maximum(f, -h["fmax"]), h["fmax"]); h["f"] = f; d.xfrc_applied[i, :3] = f
            if h["carry"]:
                for j in (i, s.id["lever"]) if n == "tool" else (i,): d.xfrc_applied[j, 2] += m.body_mass[j]*b.G
            if h["kr"]: E = h["R"] @ d.xmat[i].reshape(3, 3).T; d.xfrc_applied[i, 3:] = h["kr"]*0.5*np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]]) - h["cr"]*w
            if h["pair"]:                                                  # what goes into the connector comes back on both housings, as with a tool that reaches round them
                for sec, x in (("A", -0.02), ("B", 0.02)): mj.mj_applyFT(m, d, np.array([0, -f[1]/2, 0]), np.zeros(3), np.array([x, d.xipos[i, 1], d.xipos[i, 2]]), s.id[sec], d.qfrc_applied)
        if s.lever is not None:                                            # a hand at the end of the lever, always square to it
            j = m.joint("lever"); s.lever_F = F = float(np.clip(6000*(s.lever - d.qpos[j.qposadr[0]]) - 40*d.qvel[j.dofadr[0]], -s.lever_max, s.lever_max)); R = d.xmat[s.id["lever"]].reshape(3, 3)
            mj.mj_applyFT(m, d, R @ np.array([0, F, 0]), np.zeros(3), d.site_xpos[m.site("grip").id].copy(), s.id["lever"], d.qfrc_applied)
        if s.pull:                                                         # pulls the two sections apart, at their far ends
            d.xfrc_applied[s.id["A"], 0] -= s.pull; d.xfrc_applied[s.id["B"], 0] += s.pull
        mj.mj_step2(m, d)

    def run(s, sec, each=None):
        for _ in range(int(round(sec/s.dt))):
            s.step()
            if each: each()
        assert np.isfinite(s.d.qpos).all()

    def move(s, n, by, speed, rest=0.04, each=None):
        """Leads part n by a vector in mm at a speed in mm/s."""
        h = s.hold[n]; a = h["at"].copy(); by = np.array(by, float)/1e3; T = max(np.linalg.norm(by)*1e3/speed, 1e-9); t0 = s.d.time
        while s.d.time - t0 < T + rest:
            h["at"] = a + by*min(1, (s.d.time - t0)/T); s.step()
            if each: each()
        assert np.isfinite(s.d.qpos).all()

    # ---- the work
    def slide(s, n, to_x=0.0, speed=300.0, fmax=PUSH):
        """Pushes a coupler along the rails to a place in mm; every other direction is left to the rails. Returns place and push along the way."""
        s.grab(n, k=(100, 0, 0), kr=0.0, fmax=(fmax, 1e9, 1e9), carry=False); F = []; s.move(n, (to_x - s.x(n), 0, 0), speed, rest=0.07, each=lambda: F.append((s.x(n), s.hold[n]["f"][0]))); s.let_go(n); return np.array(F)

    def screws(s, which, Nm=b.TORQUE, sides="lr"):
        """Turns the set screws of one coupler in until each reaches the torque, as with a torque wrench, one side after the other. The first side pulls both housings against the same straight hook."""
        for side in sides:
            I = np.array([s.m.actuator(f"{which}_screw_{side}{i}").id for i in range(6)]); A = s.m.actuator_actadr[I]; s.d.ctrl[I] = np.maximum(s.d.ctrl[I], 0.4); s.run(0.02); go = np.ones(6, bool)
            for k in range(int(0.3/s.dt)):
                go &= s.torque(which)[6*"lr".index(side):][:6] < Nm; s.d.ctrl[I] = np.where(go, np.minimum(s.d.ctrl[I] + 0.04*s.dt*1e3, 2.5), s.d.act[A]); s.step()          # 0.04 mm per ms, and it stops at the torque
                if not go.any(): break
            s.run(0.01)

    def loosen(s, which): s.d.ctrl[[s.m.actuator(f"{which}_screw_{n}{i}").id for n in "lr" for i in range(6)]] = 0; s.run(0.08)

    def torque(s, which):
        """Torque in each of the 12 screws, N m."""
        return s.d.actuator_force[[s.m.actuator(f"{which}_screw_{n}{i}").id for n in "lr" for i in range(6)]]/b.clamp(1.0)

    def tips(s, which):
        """How far the 12 screw tips are past the place where they meet a rail that sits in the middle, mm."""
        return np.array([s.d.qpos[s.m.joint(f"{which}_screw_{n}{i}").qposadr[0]] for n in "lr" for i in range(6)])*1e3 - 1.0

    def lift(s, n):
        """Brings a connector half from below the slot up to the mouth of its channels."""
        q = 1 if n == "ab" else -1; s.move(n, (0, 0, -s.pose(n)[0][2]), 400); s.move(n, (0, q*(b.YF - b.PLATE_T - 1) - s.pose(n)[0][1] - q*(b.YF - b.PLATE_T) - q*20, 0), 150)

    def seat(s, n, fmax=PRESS, speed=60.0, pair=True):
        """Presses a connector half straight sideways until it stops. Returns, every 2 ms: millimetres left (worst corner), force, time, how far section A has gone aside, millimetres left (mean)."""
        q = 1 if n == "ab" else -1; s.soften(n, k=(20, 300, 20), fmax=(200, fmax, 200), pair=pair); h = s.hold[n]; C = []; N = max(1, int(0.002/s.dt)); f = 0.0
        for k in range(int(2.5/s.dt)):
            if q*h["f"][1] < fmax - 1: h["at"][1] += q*speed*1e-3*s.dt       # the hand waits while it is at its limit
            s.step(); f += q*h["f"][1]/N
            if k % N == N - 1:
                C.append((s.left(n)[0], f, s.d.time, abs(s.pose("A")[0][1]), s.mean)); f_, f = f, 0.0
                if C[-1][0] < 0.10 or (C[-1][0] < 1.0 and f_ > 1500) or (len(C) > 50 and C[-1][1] > 0.98*fmax and abs(C[-1][0] - C[-50][0]) < 0.02): break
        return np.array(C)

    def turn(s, to, speed=1.5, fmax=60.0, rest=0.08, each=None):
        """Turns the lever of the tool to an angle in degrees, with at most fmax newton at its end."""
        j = s.m.joint("lever"); a = s.d.qpos[j.qposadr[0]]; to = np.radians(to); s.lever_max = fmax; T = abs(to - a)/speed + 1e-9; t0 = s.d.time
        while s.d.time - t0 < T + rest:
            s.lever = a + (to - a)*min(1, (s.d.time - t0)/T); s.step()
            if each: each()

    # ---- the gauges
    def x(s, n): return float(s.d.xipos[s.id[n]][0]*1e3)                    # middle of a part along the busway, mm

    def pose(s, n): i = s.id[n]; return s.d.xpos[i]*1e3, s.d.xmat[i].reshape(3, 3)

    def angle(s): return float(np.degrees(s.d.qpos[s.m.joint("lever").qposadr[0]]))

    def left(s, half):
        """How far the plate of a connector half still stands off its stop: the worst of eight places in mm (both blades, both sections, near and far end), and the blade heights in the channels."""
        q = 1 if half == "ab" else -1; pc, Rc = s.pose(half); z = np.repeat(b.ZC[q], 2); out = []; dz = []
        for sec, sx in (("A", -1), ("B", 1)):
            p, R = s.pose(sec); P = np.stack([sx*np.array([30.0, 88, 30, 88]), np.full(4, q*b.YF), z]); w = R.T @ (pc[:, None] + Rc @ P - p[:, None]); out.append(b.YF - q*w[1]); dz.append(w[2] - z)
        s.mean = float(np.mean(out)); return float(np.max(out)), np.concatenate(dz)

    def off(s):
        """Section B against section A at the joint: gap, sideways, up in mm; roll, pitch, yaw in degrees."""
        (pa, Ra), (pb, Rb) = s.pose("A"), s.pose("B"); c = np.array([0, 0, b.H/2]); q = Ra.T @ (pb + Rb @ c - pa) - c; R = Ra.T @ Rb
        return np.r_[q, np.degrees([np.arctan2(R[2, 1], R[2, 2]), -np.arcsin(R[2, 0]), np.arctan2(R[1, 0], R[0, 0])])]

    def opening(s): """Gap between the two end faces at the four corners, mm."""; return np.array([s.d.site_xpos[j][0] - s.d.site_xpos[i][0] for i, j in s.corner])*1e3

    def overlap(s): """Deepest overlap of any two parts, mm. Large values would mean that the simulation cheats."""; return max((-c.dist*1e3 for c in s.d.contact), default=0.0)

    def noise(s, sec=0.5):
        """Largest movement of any part while nothing touches it, mm from peak to peak."""
        P = []; I = [i for n, i in s.id.items() if n != "lever"]; s.run(sec, each=lambda: P.append(s.d.xpos[I].copy())); return float(np.ptp(np.array(P), axis=0).max()*1e3)


def peak(C, home=1.0):
    """Largest force before the half is home, N, through a 6 ms filter."""
    f = np.convolve(C[:, 1], np.ones(3)/3, "same"); i = int(np.argmax(C[:, 0] < home)); return float(f[:i if C[:, 0].min() < home else None].max())


def push(F, dt=0.0005):
    """Largest push on a coupler, N, through a 10 ms filter."""
    n = int(0.010/dt); return float(np.convolve(np.abs(F[:, 1]), np.ones(n)/n, "same").max())
