"""scripted_run.py: two simple grippers fit the cable management arm from start to finish, as proof that the task can be done with these parts. CC0 1.0 (public domain).

Nothing is glued or teleported: every part is moved by contact with two parallel-jaw hands. A hand moves in x, y, z and turns about z. It is a soft spring with a force limit
(6 N/mm, at most 45 N sideways, 60 N up and down, 4 N m of turn), and its fingers close with 30 N each. The script knows the drawing of the rack (with a calibration error)
and looks at the arm twice (with an error); all other moves are fixed. It follows the maker's order: bar, stop bracket open, inner clip, outer clip, stop bracket shut.

    python scripted_run.py [seed]        seed 0 to 9 change the start, the errors, the friction, the drag, the spring and the weight
"""
import math, sys
import numpy as np, mujoco as mj
import cable_arm as ca, success as su

LIMIT = dict(x=45.0, y=45.0, z=60.0, w=4.0, grip=60.0)                                  # N, N m; grip is for both fingers together


def hand(n):
    f = lambda s, k: f'''<body name="finger_{n}{k}" gravcomp="1"><inertial pos="{0.005*s} 0 0.026" mass="0.06" diaginertia="2e-5 2e-5 1e-5"/><joint name="{n}{k}" type="slide" axis="{s} 0 0" range="0 0.048" damping="2"/>
        <geom name="hand_{n}{k}" class="part" type="box" size="0.005 0.010 0.026" pos="{0.005*s} 0 0.026" rgba="0.95 0.45 0.20 1" friction="PAD 0.002 0.0001"/></body>'''
    return f'''
    <body name="hand_{n}" gravcomp="1"><inertial pos="0 0 0.08" mass="0.7" diaginertia="0.002 0.002 0.001"/>
      <joint name="{n}x" type="slide" axis="1 0 0"/><joint name="{n}y" type="slide" axis="0 1 0"/><joint name="{n}z" type="slide" axis="0 0 1"/><joint name="{n}w" type="hinge" axis="0 0 1"/>
      <geom name="hand_{n}_palm" class="part" type="box" size="0.056 0.014 0.010" pos="0 0 0.064" rgba="0.80 0.82 0.85 1"/><geom class="look" type="cylinder" size="0.022 0.03" pos="0 0 0.104" rgba="0.80 0.82 0.85 1"/>
      {f(-1, "a")}{f(1, "b")}
    </body>'''


ACT = "<actuator>" + "".join(f'<position name="{n}{a}" joint="{n}{a}" kp="{kp}" kv="{kv}" forcerange="-{F} {F}"/>' for n in "LR" for a, kp, kv, F in (("x", 6000, 150, LIMIT["x"]), ("y", 6000, 150, LIMIT["y"]), ("z", 8000, 170, LIMIT["z"]), ("w", 40, 0.9, LIMIT["w"]), ("a", 6000, 40, LIMIT["grip"]))) + "</actuator>\n"
EQ = "".join(f'<joint joint1="{n}b" joint2="{n}a" polycoef="0 1 0 0 0" solref="0.002 1"/>' for n in "LR")
rot = lambda deg, v: np.array([math.cos(math.radians(deg))*v[0] - math.sin(math.radians(deg))*v[1], math.sin(math.radians(deg))*v[0] + math.cos(math.radians(deg))*v[1]])


class Run:
    """One trial. seed None: nominal parts, no errors. record: called 20 times a second with (time, model, data, steps, score)."""
    PARK = dict(L=(120.0, 190.0, 190.0, 0.0, 30.0), R=(120.0, -190.0, 190.0, 0.0, 30.0))                    # x, y, z of the fingertips in mm, turn in degrees, half opening in mm

    def __init__(s, seed=None, record=None, start=None, timestep=0.0002, **over):
        r = s.rng = np.random.default_rng(seed); n = (lambda k: float(r.normal(0, k))) if seed is not None else (lambda k: 0.0); u = (lambda a, b: float(r.uniform(a, b))) if seed is not None else (lambda a, b: (a + b)/2)
        p = {} if seed is None else dict(hinge_drag=ca.P0["hinge_drag"]*u(0.5, 1.8), catch_N=ca.P0["catch_N"]*u(0.85, 1.15), clip_mu=u(0.15, 0.25), arm_kg=ca.P0["arm_kg"]*u(0.77, 1.15), rail_drag=u(3, 12)); p.update(over); s.params = p
        s.m = mj.MjModel.from_xml_string(ca.mjcf(extra=(hand("L") + hand("R")).replace("PAD", f"{u(0.7, 1.1):.3f}"), tail="  " + ACT, eq=EQ, timestep=timestep, **p)); s.d = mj.MjData(s.m); s.noise = n; s.cal = np.array([n(0.4), n(0.4), n(0.3)]); s.dt = timestep
        st = dict(ca.START); st.update(elbow_xy=(ca.ELBOW_START[0] + u(-4, 4), ca.ELBOW_START[1] + u(-4, 4)), yaw=u(-1.5, 1.5), open_deg=ca.OPEN_START + u(-2, 2), bar_deg=st["bar_deg"] + u(-3, 3)); st.update(start or {}); s.t = {k: np.array(v, float) for k, v in s.PARK.items()}
        for h in "LR":
            for a, v in zip("xyzw", s.t[h]): s.d.qpos[s.m.joint(h + a).qposadr[0]] = math.radians(v) if a == "w" else v/1e3
            for f in "ab": s.d.qpos[s.m.joint(h + f).qposadr[0]] = s.t[h][4]/1e3
        ca.put(s.m, s.d, **st); s.trial = su.Trial(); s.record, s.ids, s.peak, s.k, s.log = record, {h: [s.m.actuator(h + a).id for a in "xyzwa"] for h in "LR"}, 0.0, 0, []; s.go(0.3)

    def send(s):
        for h in "LR": x, y, z, w, o = s.t[h]; s.d.ctrl[s.ids[h]] = [x/1e3, y/1e3, z/1e3, math.radians(w), o/1e3]

    def go(s, sec, L=None, R=None, path=None):
        """Moves both hands to their new targets in sec seconds, gently in and out; path(q), q from 0 to 1, gives targets along a curve instead."""
        a = {h: v.copy() for h, v in s.t.items()}; b = {h: a[h].copy() for h in "LR"}
        for h, v in (("L", L), ("R", R)):
            for i, x in enumerate(v or ()):
                if x is not None: b[h][i] = x
        n = max(1, int(sec/s.dt/10))
        for i in range(n):
            q = (i + 1)/n; q = q*q*(3 - 2*q)
            if path: s.t.update({h: np.array(v, float) for h, v in path(q).items()})
            else: s.t = {h: a[h] + q*(b[h] - a[h]) for h in "LR"}
            s.send(); mj.mj_step(s.m, s.d, 10); s.k += 10
            if s.k % 250 == 0:
                S = su.from_mujoco(s.m, s.d); s.trial.add(s.d.time, S, su.hands_gap(s.m, s.d)); s.peak = max(s.peak, float(np.abs(s.d.actuator_force[[s.ids[h][i] for h in "LR" for i in (0, 1)]]).max()))
                r = su.steps(S); s.log.append((round(s.d.time, 2), su.score(S), {k: v["ok"] for k, v in r.items()}))
                if s.record: s.record(s.d.time, s.m, s.d, r, su.score(S))

    def look(s):
        """Where the arm is, as a camera would say it: hinge axis (mm), heading and opening (degrees), each with an error."""
        b = s.d.body("inner_basket"); q = s.d.qpos[s.m.joint("outer_basket").qposadr[0]]; return b.xpos[:2]*1e3 + [s.noise(0.4), s.noise(0.4)], math.degrees(math.atan2(b.xmat[3], b.xmat[0])) + s.noise(0.15), math.degrees(q) + s.noise(0.3)

    # ------------------------------------------------------------------- the task, in the maker's order
    def bar(s, frm=None):
        """Right hand, closed: swings the support bar in on its pin until the plunger jumps up."""
        pin = np.array(ca.BAR_PIN) + s.cal[:2]; at = np.array([328.0 - 10.0, -190.0]) - ca.BAR_PIN; P = lambda deg, z: (*(pin + rot(-deg, at)), z + s.cal[2], -deg, 0.0); b0 = 20.0 if frm is None else frm; b1 = b0 + 6
        s.go(0.8, R=P(b1, 110)); s.go(0.4, R=P(b1, 48.5)); s.go(2.4, path=lambda q: dict(R=P(b1 + q*(-1.1 - b1), 48.5))); s.go(0.25); s.go(0.4, R=P(3, 48.5)); s.go(0.4, R=P(3, 135))

    def stop_grip(s, deg, z, o, r=26.0): return (*(np.array(ca.STOP_AXIS) + s.cal[:2] + r*np.array([-math.sin(math.radians(deg)), math.cos(math.radians(deg))])), z + s.cal[2], deg, o)
    def stop_behind(s, deg, z, gap=0.0): return (*(np.array(ca.STOP_AXIS) + s.cal[:2] + rot(deg, (-ca.STOP_T/2 - 10.0 - gap, 33.0))), z + s.cal[2], deg, 0.0)

    def stop_open(s):
        """Right hand: grips the blue plate, presses it down, turns it out of the way; it springs up again."""
        G = s.stop_grip; s.go(0.8, R=G(0, 135, 13)); s.go(0.4, R=G(0, 66, 13)); s.go(0.25, R=G(0, 66, 0)); s.go(0.2, R=G(0, 60, 0)); s.go(1.2, path=lambda q: dict(R=G(92.5*q, 60, 0))); s.go(0.25, R=G(91, 67, 0)); s.go(0.2, R=G(91, 67, 13)); s.go(0.4, R=G(91, 135, 13))

    def hands_on(s, hinge, yaw, z, o, side=(0, 0)):
        """Both hands on the inner basket, 325 and 105 mm from the hinge axis, given where the hinge axis is and how the basket points."""
        return dict((h, (*(hinge + rot(yaw, (25.0, r)) + dy), z, yaw, o)) for h, r, dy in (("L", 325.0, s.off["L"]), ("R", 105.0, s.off["R"])))

    def pick(s):
        """Both hands: take the inner basket on the bench and lift it."""
        s.off = dict(L=np.zeros(2), R=np.zeros(2)); e, yaw, _ = s.look(); H = s.hands_on; s.go(1.0, **H(e, yaw, 110, 31)); s.go(0.7, **H(e, yaw, 6.5, 31)); s.go(0.3, **H(e, yaw, 6.5, 0)); s.go(0.9, **H(e, yaw, 106.5, 0)); s.lift = 6.5
        e2, y2, _ = s.look(); s.off = {h: s.t[h][:2] - (e2 + rot(y2, (25.0, r))) for h, r in (("L", 325.0), ("R", 105.0))}; s.turn = yaw - y2            # a second look: how the arm sits in the hands

    def inner(s):
        """Both hands: over the opened stop bracket, down to the height of the tab, and push until the inner clip snaps on."""
        home = np.array(ca.ELBOW) + s.cal[:2]; z = ca.LEVEL + s.lift + s.cal[2] + 0.2; H = lambda dx, z: {h: (*v[:3], s.turn, 0.0) for h, v in s.hands_on(home + [dx, 0], 0.0, z, 0.0).items()}
        s.go(1.4, **H(-38, z + 42)); s.go(0.7, **H(-38, z)); s.go(1.3, **H(9, z)); s.go(0.25); s.go(0.25, **H(1, z)); o = {h: (None, None, None, None, 31) for h in "LR"}; s.go(0.3, **o); s.go(0.6, L=(None, None, 175), R=(None, None, 175))

    def outer(s):
        """Left hand, closed: swings the outer basket shut about the elbow until the outer clip snaps on. The inner basket must be let go first: a finger between the baskets would block it.
        It pushes at the very end of the basket, right behind the clip. 40 mm nearer to the elbow, the clip's resistance levers the hinge end 29 mm in towards the server and the clip stays 0.3 mm open."""
        e, yaw, op = s.look(); a = np.array([-47.5 - 10.0, 393.0]); P = lambda deg, z: (*(e + rot(yaw + deg, a)), z, yaw + deg, 0.0)
        s.go(0.9, L=P(op + 5, 135), R=s.PARK["R"]); s.go(0.5, L=P(op + 5, 68)); s.go(2.0, path=lambda q: dict(L=P(op + 5 - q*(op + 6.7), 68))); s.go(0.25); s.go(0.4, L=P(3.5, 68)); s.go(0.4, L=P(3.5, 135))

    def stop_shut(s):
        """Right hand: press, turn half way back, let go, and push it shut from behind; the key springs up into its groove."""
        G, B = s.stop_grip, s.stop_behind; s.go(0.8, R=G(90, 135, 13), L=s.PARK["L"]); s.go(0.4, R=G(90, 66, 13)); s.go(0.25, R=G(90, 66, 0)); s.go(0.2, R=G(90, 60, 0)); s.go(0.8, path=lambda q: dict(R=G(90 - 46*q, 60, 0))); s.go(0.2, R=G(44, 60, 13)); s.go(0.3, R=G(44, 135, 13))
        s.go(0.4, R=B(58, 135, 4)); s.go(0.35, R=B(58, 66, 4)); s.go(1.1, path=lambda q: dict(R=B(58 - 61*q, 66, 4*(1 - q)))); s.go(0.25); s.go(0.3, R=B(6, 66, 10)); s.go(0.35, R=B(6, 135, 10))

    def park(s, wait=1.6): s.go(0.8, L=s.PARK["L"], R=s.PARK["R"]); s.go(wait)

    def everything(s): s.bar(); s.stop_open(); s.pick(); s.inner(); s.outer(); s.stop_shut(); s.park(); return s.trial.result()


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else None; r = Run(seed); last = [None]
    for name in ("bar", "stop_open", "pick", "inner", "outer", "stop_shut", "park"):
        getattr(r, name)(); S = su.from_mujoco(r.m, r.d); print(f"{r.d.time:5.1f} s  after {name:9s} score {su.score(S):.2f}  still open: {su.why(S)}")
    print("result", r.trial.result(), "| largest sideways force of a hand", round(r.peak, 1), "N"); print(su.slide_test(r.m, r.d))
