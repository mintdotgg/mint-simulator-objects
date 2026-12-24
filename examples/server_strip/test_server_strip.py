"""python test_server_strip.py: what each of the five stages does, in MuJoCo.

Prints PASS or FAIL for every check with the worst of its five seeds, writes tests.json and curves.json, exits 1 on a failure.
Every seed has another friction (0.20 to 0.30) and another direction of pull, tilt or error. Parts are lifted by a hand of 1 kg on a sprung arm:
3 N/mm sideways, 20 N/mm up and down, 15 N m/rad, at most 100 N. So it can be off, turned or late, as a robot's hand is. Forces are those of the arm."""
import json, math, re, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np, mujoco as mj, server_strip as S

UP = math.pi/2
LEFT = {n: S.PARTS[i:] for i, n in enumerate(S.PARTS)}                # what is still in the server when a part's turn comes
START = dict(shroud=62.0, bar=50.0, riser=60.0, fan=75.0, cage=75.0)  # mm above the seat: clear of every guide


def turn(v):
    a = float(np.linalg.norm(v)); q = np.array([1.0, 0, 0, 0]); R = np.zeros(9)
    if a > 0: mj.mju_axisAngle2Quat(q, np.asarray(v, float)/a, a)
    mj.mju_quat2Mat(R, q); return R.reshape(3, 3)


class Sim:
    def __init__(s, seed=0, hands=(), extra=None, **kw):
        """hands: the parts that a hand can hold. extra: a function that changes the file. Everything else goes to server_strip.mjcf."""
        s.rng = np.random.default_rng(seed); kw.setdefault("mu", 0.25*s.rng.uniform(0.8, 1.2)); x = S.mjcf(**kw); s.lift = kw.get("lift") or {}
        for n in hands: x = arm(x, n, s.lift.get(n, 0))
        s.m = mj.MjModel.from_xml_string(extra(x) if extra else x); s.d = mj.MjData(s.m); mj.mj_forward(s.m, s.d); s.dt = s.m.opt.timestep; s.peak = {}

    def run(s, sec, *ctrl, stop=None):
        n = max(1, int(round(sec/s.dt)))
        for k in range(n):
            s.d.xfrc_applied[:] = 0; s.d.qfrc_applied[:] = 0
            for c in ctrl: c((k + 1)/n)
            mj.mj_step(s.m, s.d)
            if k % 200 == 0 and not np.isfinite(s.d.qpos).all(): raise RuntimeError("the simulation blew up")
            if stop and stop(): break
        return s

    def q(s, joint): return float(s.d.qpos[s.m.joint(joint).qposadr[0]])
    def off(s, part): return 1000*s.d.xpos[s.m.body(part).id] - np.array(S.CENTRE[part])       # mm from the seat
    def angle(s, part): return S.moved(s.m, s.d)[part][1]
    def place(s, site): return 1000*s.d.site_xpos[s.m.site(site).id]

    def force(s, body, site, F):                                      # a plain force at a point, N
        q = np.zeros(s.m.nv); mj.mj_applyFT(s.m, s.d, np.asarray(F, float), np.zeros(3), s.d.site_xpos[s.m.site(site).id].copy(), s.m.body(body).id, q); s.d.qfrc_applied += q

    def pull(s, part, F, site=None, wander=0.0):
        """Pulls at the grip without guiding the part: the harshest way. wander: degrees off the straight direction."""
        F = np.asarray(F, float); w = s.rng.normal(size=3); F = turn(math.radians(wander)*w/np.linalg.norm(w))@F; return lambda u: s.force(part, site or "grip_" + part, F*min(1, 3*u))

    def tilt(s, deg, phi):
        def f(u): a = math.radians(deg)*min(1, 2*u); s.m.opt.gravity[:] = 9.81*np.array([math.sin(a)*math.cos(phi), math.sin(a)*math.sin(phi), -math.cos(a)])
        return f

    # the releases ------------------------------------------------------------------------------------------------
    def pinch(s, part, F=10.0, ramp=False):
        """Two fingers: one on the latch, one on the part behind it. Equal and opposite, so they do not push the part away."""
        body, press, rest, e = dict(fan=("fan_latch", "press_fan", "rest_fan", -1), bar=("bar_latch", "press_bar", "web_bar", 1))[part]
        def f(u): k = e*F*(min(1, 2*u) if ramp else 1); s.force(body, press, (0, k, 0)); s.force(part, rest, (0, -k, 0))
        return f

    def lead(s, joint, to, limit=2.0):                                # turns a lever or the knob; keeps the largest torque it took
        j = s.m.joint(joint); a0 = s.q(joint)
        def f(u): t = float(np.clip(4*(a0 + (to + 0.05*np.sign(to - a0) - a0)*min(1, u/0.8) - s.q(joint)) - 0.02*s.d.qvel[j.dofadr[0]], -limit, limit)); s.d.qfrc_applied[j.dofadr[0]] += t; s.peak[joint] = max(s.peak.get(joint, 0), abs(t) if abs(s.q(joint) - a0) < 0.8*abs(to - a0) else 0)
        return f

    def levers(s, to): return s.lead("lever_r", to), s.lead("lever_l", to)

    def release(s, part, *with_):
        """Uses the release of a part, as the manual says; returns what has to go on while it is lifted."""
        if part == "bar": s.run(0.3, s.lead("bar_knob", UP, 0.5), *with_)
        if part == "cage": s.run(0.4, *s.levers(UP), *with_)
        if part in ("bar", "fan"): s.run(0.2, s.pinch(part, ramp=True), *with_); return [s.pinch(part)]
        return []


def arm(x, part, lift=0.0, k=3000.0, kz=20000.0, kr=15.0, limit=100.0):
    """Adds a hand to the file: 1 kg on three sprung slides and three sprung hinges. It touches nothing; a weld fixes it to the part once it holds on."""
    at = [v/1000 for v in GRIPS.get(part, S.GRIP[part])]; at[2] += lift/1000; j = a = ""; n = f"hand_{part}"
    for i, (t, K, m, top) in enumerate((("slide", k, 1.0, limit), ("slide", k, 1.0, limit), ("slide", kz, 1.0, limit), ("hinge", kr, 0.0025, 30), ("hinge", kr, 0.0025, 30), ("hinge", kr, 0.0025, 30))):
        ax = " ".join("1" if q == i % 3 else "0" for q in range(3)); j += f'<joint name="{n}_{i}" type="{t}" axis="{ax}"/>'; a += f'<position name="{n}_{i}" joint="{n}_{i}" kp="{K:g}" kv="{1.6*math.sqrt(K*m):.5g}" forcerange="{-top:g} {top:g}"/>'
    x = x.replace("</worldbody>", f'<body name="{n}" pos="{S.g(*at)}" gravcomp="1"><inertial mass="1" pos="0 0 0" diaginertia="0.0025 0.0025 0.0025"/>{j}</body></worldbody>')
    return x.replace("</mujoco>", f'<equality><weld name="{n}" body1="{n}" body2="{part}" active="false" solref="0.004 1" solimp="0.99 0.9995 0.0001"/></equality><actuator>{a}</actuator></mujoco>')


GRIPS = {}                                                            # places to hold a part other than its grip, for one test


class Hand:
    """Holds one part. The target is an offset in mm and a turn in degrees from the part's seat."""
    def __init__(s, sim, part):
        s.s, s.part, m = sim, part, sim.m; n = f"hand_{part}"; s.u = [m.actuator(f"{n}_{i}").id for i in range(6)]; s.h = sim.lift.get(part, 0); sim.d.eq_active[m.equality(n).id] = 1; s.F = s.top = s.low = 0.0; s.log = []

    def hold(s, off, rot=(0, 0, 0)):
        c = s.s.d.ctrl; c[s.u[:3]] = (off[0]/1000, off[1]/1000, (off[2] - s.h)/1000); c[s.u[3:]] = np.radians(rot); s.F = float(s.s.d.actuator_force[s.u[2]]); s.top = max(s.top, s.F); s.low = min(s.low, s.F)

    def path(s, a, b, rot=(0, 0, 0), track=False):
        a, b = np.asarray(a, float), np.asarray(b, float)
        def f(u):
            s.hold(a + (b - a)*u, rot)
            if track: s.log.append((float(s.s.off(s.part)[2]), s.F))
        return f


def R(name, value, unit, need, ok, pick=max): return dict(name=name, value=float(value), unit=unit, need=need, ok=bool(ok), pick=pick.__name__)


def take_out(s, part, off=(0, 0), speed=40.0, track=False):
    """Uses the release and lifts the part by hand. off: the hand drifts sideways by so many mm in the first 5 mm of the way."""
    h = Hand(s, part); H = START[part] + 5; go = s.release(part, h.path((0, 0, 0), (0, 0, 0))); h.top = 0.0; h.log.clear(); others = [n for n in S.moved(s.m, s.d) if n != part]; p0 = {n: s.off(n) for n in others}
    T, t0 = H/speed + 0.08, s.d.time
    def up(u):
        t = s.d.time - t0; z = speed*(t - 0.08*(1 - math.exp(-t/0.08))); w = min(1, z/5); h.hold((off[0]*w, off[1]*w, z))      # a smooth start, so that the hand's own mass does not show in the force
        if track: h.log.append((float(s.off(part)[2]), h.F))
    s.run(T, *go, up); s.near = max([float(np.linalg.norm(s.off(n) - p0[n])) for n in others] or [0.0]); return h


# ------------------------------------------------------------------ 1 stays
def tilted(seed):
    """Tilted by 20 degrees to the front, right, back, left and any side: gravity turns, the server stands still. First everything in, then each part as it is when its turn comes, with nothing above it."""
    phi = [0, UP, 2*UP, 3*UP][seed] if seed < 4 else 2.4; play = dict(shroud=1.0, bar=1.0, riser=0.5, fan=0.8, cage=2.1); r = []; lift = 0.0; ok = True; slide = 0.0
    for n in S.PARTS:
        s = Sim(seed, parts=LEFT[n]); s.run(0.9, s.tilt(20, phi))
        for k in (S.PARTS if n == "shroud" else (n,)): o = s.off(k); w = float(np.hypot(*o[:2])); lift = max(lift, abs(float(o[2]))); slide = max(slide, w); ok = ok and w < play[k] + 0.2
    return [R("tilted by 20 degrees, everything in and each part when its turn comes: largest lift off the seat", lift, "mm", "< 0.1", lift < 0.1), R("tilted by 20 degrees: largest slide, all of it play in the guides", slide, "mm", "< the part's clearance + 0.2", ok)]


def pulled(seed):
    """Twice the stated hold, without the release: where the part stands after 0.8 s, and how far it creeps in the 2 s after that."""
    out = []; a = [0, UP, 2*UP, 3*UP, 0.7][seed]; H = S.HOLD_N; creep = {}
    for n, most, note in (("shroud", 1.1, "its play is 0.6 x 0.8"), ("bar", 1.2, "latches have 0.5 of play"), ("riser", 1.0, "it lets go after 3.5"), ("fan", 2.5, "latch has 0.5 of play, the fan tips in its bay"), ("cage", 1.5, "hooks have 0.5 of play")):
        s = Sim(seed, parts=LEFT[n]); at = (lambda: float(s.place("push_riser")[2] - S.RISER_Z[2])) if n == "riser" else (lambda: float(np.hypot(*s.off(n)[:2]))) if n == "shroud" else (lambda: float(s.off(n)[2]))
        f = s.pull(n, (2*H[n]*math.cos(a), 2*H[n]*math.sin(a), 0) if n == "shroud" else (0, 0, 2*H[n]), wander=0 if n == "shroud" else 5); s.run(0.8, f); z = at(); s.run(2.0, lambda u: f(1)); creep[n] = abs(at() - z)
        name = f"shroud pushed sideways with {2*H[n]:.0f} N: moves" if n == "shroud" else f"riser pulled up with {2*H[n]:.0f} N at its front grip: its connector rises" if n == "riser" else f"{n} pulled up with {2*H[n]:.0f} N, not released: rises"; out.append(R(name, z, "mm", f"< {most}, {note}", abs(z) < most))
    out += [R(f"{n}, the same pull held for 2 s more: creeps", c, "mm", "< 0.15", c < 0.15) for n, c in creep.items()]; return out


# ------------------------------------------------------------------ 2 comes out with its release, at its force
def out(seed):
    r = []; lo_hi = dict(shroud=(4, 8), bar=(3, 8), riser=(25, 35), fan=(11, 16), cage=(11, 18)); how = dict(shroud="lifted at its grip", bar="knob turned, front latch pinched with 10 N", riser="lifted at its front grip", fan="latch pinched with 10 N", cage="both levers up")
    for n in S.PARTS:
        s = Sim(seed, (n,), parts=LEFT[n]); h = take_out(s, n); a, b = lo_hi[n]; z = s.off(n)[2]; r.append(R(f"{n} comes out ({how[n]}): largest force, weight included", h.top, "N", f"{a} to {b}, and out", a <= h.top <= b and z > START[n] and s.angle(n) < 4)); r.append(R(f"{n} comes out: the parts whose turn is later move", s.near, "mm", "< 0.5", s.near < 0.5))
        if n == "bar": r.append(R("torque that turns the knob", s.peak["bar_knob"], "N m", "0.05 to 0.2", 0.05 < s.peak["bar_knob"] < 0.2))
        if n == "cage": f = max(s.peak["lever_r"], s.peak["lever_l"])/0.053; r.append(R("force at the tip that opens a cage lever", f, "N", "3 to 6", 3 < f < 6))
    return r


# ------------------------------------------------------------------ 3 a half release is no release
def half(seed):
    r = []
    for n in ("fan", "bar"):
        s = Sim(seed, parts=LEFT[n]); s.run(0.3, *([s.lead("bar_knob", UP, 0.5)] if n == "bar" else [])); s.run(0.2, s.pinch(n, 5, True)); s.run(0.8, s.pinch(n, 5), s.pull(n, (0, 0, 2*S.HOLD_N[n]))); z = s.off(n)[2]; most = 2.5 if n == "fan" else 13; r.append(R(f"{n} latch pinched with 5 N only, pulled up with {2*S.HOLD_N[n]:.0f} N: rises", z, "mm", f"< {most}" + (", held at its front end" if n == "bar" else ""), z < most))
    s = Sim(seed, parts=LEFT["fan"]); s.run(0.3, s.pull("fan", (0, 0, 60))); F = s.pull("fan", (0, 0, 60)); s.run(0.6, lambda u: F(1), s.pinch("fan", 10, True)); z = s.off("fan")[2]; r.append(R("fan pulled with 60 N first, latch pinched with 10 N after: still locked by friction, rises", z, "mm", "< 2.5", z < 2.5))
    s = Sim(seed, parts=LEFT["cage"]); s.run(0.3, *s.levers(math.radians(25))); s.run(0.8, s.pull("cage", (0, 0, 150))); z = s.off("cage")[2]; r.append(R("cage levers only 25 degrees up, 150 N: rises", z, "mm", "< 1.8", z < 1.8))
    s = Sim(seed, parts=LEFT["cage"]); s.run(0.4, s.lead("lever_r" if seed % 2 else "lever_l", UP)); s.run(0.8, s.pull("cage", (0, 0, 75))); z = s.off("cage")[2]; r.append(R("only one cage lever up, 75 N: the middle rises, the other end is held", z, "mm", "< 30 of 75", z < 30))
    # stopped short: a part that is not all the way in must not count as latched
    s = Sim(seed, ("fan",), parts=LEFT["fan"], lift=dict(fan=START["fan"])); h = Hand(s, "fan"); s.run(1.2, h.path((0, 0, START["fan"]), (0, 0, 4))); s.d.eq_active[:] = 0; s.run(0.2); F = s.pull("fan", (0, 0, 30)); s.run(0.6, F, stop=lambda: s.off("fan")[2] > 40); z = s.off("fan")[2]; r.append(R("fan put back but stopped 4 mm short: it is not latched, 30 N takes it out, rises", z, "mm", "> 20", z > 20, min))
    s = Sim(seed, ("bar",), parts=LEFT["bar"], lift=dict(bar=START["bar"])); h = Hand(s, "bar"); s.run(0.3, s.lead("bar_knob", UP, 0.5), h.path((0, 0, START["bar"]), (0, 0, START["bar"]))); s.run(0.9, h.path((0, 0, START["bar"]), (0, 0, 0))); s.d.eq_active[:] = 0; s.run(0.2); s.run(0.6, s.pull("bar", (0, 0, 40)), stop=lambda: s.off("bar")[2] > 40); z = s.off("bar")[2]; r.append(R("bar laid in, front end not pressed until it clicks: 40 N takes it out, rises", z, "mm", "> 20", z > 20, min)); return r


# ------------------------------------------------------------------ 4 wrong order
def order(seed):
    r = []
    s = Sim(seed); s.run(0.8, s.pull("riser", (0, 0, 60), wander=5)); z = s.off("riser")[2]; r.append(R("riser pulled with 60 N, shroud and bar still in: rises", z, "mm", "< 2.0", z < 2.0))
    s = Sim(seed, parts=LEFT["bar"]); s.run(0.8, s.pull("riser", (0, 0, 60), wander=5)); z = s.off("riser")[2]; r.append(R("riser pulled with 60 N, shroud out, bar still in: rises", z, "mm", "< 2.0", z < 2.0))
    s = Sim(seed); s.run(0.8, s.pull("cage", (0, 0, 150), wander=5)); z = s.off("cage")[2]; r.append(R("cage pulled with 150 N, levers closed, everything in: rises", z, "mm", "< 1.5", z < 1.5))
    s = Sim(seed, ("fan",)); h = Hand(s, "fan"); go = s.release("fan", h.path((0, 0, 0), (0, 0, 0))); s.run(1.0, *go, h.path((0, 0, 0), (0, 0, 20)), stop=lambda: s.off("fan")[2] > 15); w = float(np.linalg.norm(s.off("shroud"))); r.append(R("fan released and lifted 15 mm, shroud still in: it pushes the shroud up by", w, "mm", "> 2: a part moved before its turn", w > 2, min))
    s = Sim(seed, parts=LEFT["bar"]); s.run(0.3, s.lead("bar_knob", UP, 0.5)); s.run(0.8, s.pull("bar", (0, 0, 80))); z = s.place("web_bar")[2] - 55; r.append(R("bar pulled with 80 N, knob turned, front latch forgotten: its front end rises", z, "mm", "< 2.0", z < 2.0))
    s = Sim(seed, parts=LEFT["bar"]); s.run(0.2, s.pinch("bar", ramp=True)); s.run(0.8, s.pinch("bar"), s.pull("bar", (0, 0, 80))); z = s.off("bar")[2]; r.append(R("bar pulled with 80 N, front latch pinched, knob forgotten: rises", z, "mm", "< 1.5", z < 1.5))
    s = Sim(seed, ("fan",), parts=LEFT["fan"]); s.run(0.4, *s.levers(UP)); h = Hand(s, "fan"); s.run(1.2, h.path((0, 0, 0), (0, 0, 45))); z = s.off("cage")[2]; r.append(R("fan lifted without its latch, cage levers up (as in the clip): the cage comes along, rises", z, "mm", "> 20: a part moved before its turn", z > 20, min))
    g = np.zeros(1, np.int32); hit = []
    for left in (S.PARTS, LEFT["bar"]): s = Sim(0, parts=left); mj.mj_ray(s.m, s.d, np.array([0.450, -0.0835, 0.3]), np.array([0, 0, -1.0]), None, 1, -1, g); hit.append(s.m.geom(int(g[0])).name)
    ok = hit[0].startswith("shroud") and hit[1].startswith("bar_latch"); r.append(R("a finger from above meets the bar's front latch only when the shroud is out", ok, "yes = 1", "1", ok, min)); return r


# ------------------------------------------------------------------ 5 goes back in, from 1 mm off and 1 degree turned
def put_back(seed, n, **over):
    """The part comes down by hand from above its guides, 1 mm to one side and turned by 1 degree about any axis, all the way; then it is let go."""
    if n == "riser": GRIPS.update(riser=(S.PLUG_X, S.RISER_Y, S.RISER_Z[2]))                            # pushed above its connector
    s = Sim(seed, (n,), parts=LEFT[n], lift={n: START[n]}, **over); GRIPS.clear(); a = s.rng.uniform(0, 4*UP); w = s.rng.normal(size=3); w /= np.linalg.norm(w); o = (math.cos(a), math.sin(a)); top, end = (*o, START[n]), (*o, -3); h = Hand(s, n); stay = h.path(top, top, w)
    if n == "cage": s.run(0.3, *s.levers(UP), stay)
    if n == "bar": s.run(0.3, s.lead("bar_knob", UP, 0.5), stay)
    s.run((START[n] + 3)/60, h.path(top, end, w)); s.run(0.15, h.path(end, end, w))
    if n == "bar": s.run(0.25, h.path(end, end, w), s.pull("bar", (0, 0, -25), "web_bar")); s.run(0.3, s.lead("bar_knob", 0, 0.5))      # the other hand presses the front end until it clicks
    if n == "cage": s.run(0.3, *s.levers(0))
    s.d.eq_active[:] = 0; s.run(0.2); return s


def back(seed):
    r = []
    for n in S.PARTS:
        s = put_back(seed, n); z = abs(s.off(n)[2]); r.append(R(f"{n} put back from 1 mm off and 1 degree turned: left above its seat", z, "mm", "< 0.1", z < 0.1 and np.hypot(*s.off(n)[:2]) < 2.2))
        F = (S.HOLD_N[n], 0, 0) if n == "shroud" else (0, 0, S.HOLD_N[n]); s.run(0.5, s.pull(n, F)); e = float(np.linalg.norm(s.off(n))); r.append(R(f"{n} put back, then pulled with its stated {S.HOLD_N[n]:.0f} N: from its seat", e, "mm", "< 2.6", e < 2.6))
    return r


# ------------------------------------------------------------------ 6 closer to a robot
def off_side(seed, n, **over):
    a = seed*2*math.pi/5 + 0.3; s = Sim(seed, (n,), parts=LEFT[n], **over); return s, take_out(s, n, off=(4.4*math.cos(a), 4.4*math.sin(a)))


def side(seed):
    r = []
    for n, most in (("riser", 45), ("fan", 30), ("cage", 30)):
        s, h = off_side(seed, n); z = s.off(n)[2]; r.append(R(f"{n} lifted by a hand that is 4.4 mm off to one side: comes out at", h.top, "N", f"< {most}, and out", h.top < most and z > START[n] - 3))
    s = Sim(seed, parts=LEFT["riser"]); s.run(0.6, s.pull("riser", (0, 10*(1 if seed % 2 else -1), 0), "push_riser")); r.append(R("riser pushed sideways with 10 N at its top edge: tilts", s.angle("riser"), "degrees", "< 3", s.angle("riser") < 3)); return r


def fingers(x, at, gap, pads=(0.010, 0.004, 0.012)):
    """Adds two finger pads on a rail that moves up and down: contact only, friction 0.8 as rubber. at: middle of the grip in mm, gap: opening in mm."""
    X, Y, Z = (v/1000 for v in at); g = S.g
    f = "".join(f'<body name="pad_{n}" pos="0 {e*(gap/2000 + pads[1]):.6g} 0"><joint name="pad_{n}" type="slide" axis="0 {-e} 0" range="-0.02 0.03" damping="20" armature="0.1"/><geom name="pad_{n}" type="box" size="{g(*pads)}" friction="0.8 0.005 0.0001" mass="0.05"/></body>' for n, e in (("r", 1), ("l", -1)))
    x = x.replace("</worldbody>", f'<body name="robot" pos="{g(X, Y, Z)}" gravcomp="1"><joint name="robot_z" type="slide" axis="0 0 1" damping="50" armature="1"/><geom type="box" size="0.01 0.03 0.005" pos="0 0 0.06" mass="0.5" contype="0" conaffinity="0"/>{f}</body></worldbody>')
    return x.replace("</mujoco>", f'<actuator><position name="robot_z" joint="robot_z" kp="20000" kv="400" forcerange="-150 150"/><motor name="pad_r" joint="pad_r"/><motor name="pad_l" joint="pad_l"/></actuator></mujoco>')


def squeeze(part, F, seed):
    at, gap = (((220, (S.BAY[2] - 18.0 + S.BAY[2] + 30.2)/2, 84.5), 52) if part == "fan" else ((462, S.RISER_Y, 57), 8)); s = Sim(seed, parts=LEFT[part], extra=lambda x: fingers(x, at, gap)); s.d.ctrl[0] = 0
    for k in range(int(0.25/s.dt)): s.d.ctrl[1:] = F*min(1, k*s.dt/0.1); mj.mj_step(s.m, s.d)
    n = int(1.4/s.dt)
    for k in range(n): s.d.ctrl[0] = 0.07*(k + 1)/n; mj.mj_step(s.m, s.d)
    return s.off(part)[2], s


def gripper(seed):
    r = []
    for part, F, need in (("fan", 15, 1), ("fan", 6, 0), ("riser", 25, 1), ("riser", 12, 0)):
        z, s = squeeze(part, F, seed); ok = z > 55 if need else z < 10; what = dict(fan="over the latch and the recess", riser="on the board")[part]; r.append(R(f"two rubber fingers {what} squeeze the {part} with {F} N and lift 70 mm: it rises", z, "mm", "> 55, one motion opens the latch and lifts" if need and part == "fan" else "> 55" if need else "< 10, " + ("the latch stays shut" if part == "fan" else "the fingers slip"), ok, min if need else max))
    return r


def whole_job(seed, clip=False):
    """All five in order, each laid on the table and let go, scored by one rule: a part that moves before its turn is a failure."""
    table = lambda x: x.replace("</worldbody>", '<geom name="table" type="plane" size="3 3 0.1" pos="0 0 -0.0005" rgba="0.9 0.9 0.9 1"/></worldbody>')
    s = Sim(seed, S.PARTS, extra=table, **(dict(released=True, fans=(3,)) if clip else {})); done = 0; worst = 0.0; spots = dict(shroud=(0, 520), bar=(-250, -480), riser=(-420, -330), fan=(120, 420), cage=(40, -520)); s.run(0.1)
    for i, n in enumerate(S.PARTS):
        later = S.PARTS[i + 1:]; p0 = {k: s.off(k) for k in later}; h = Hand(s, n); H = 130; x, y = spots[n]; low = 2 - BOTTOM[n]
        go = [] if clip and n != "fan" else s.release(n, h.path((0, 0, 0), (0, 0, 0)))
        s.run(H/110, *go, h.path((0, 0, 0), (0, 0, H))); s.run(0.5, h.path((0, 0, H), (x, y, H))); s.run(0.6, h.path((x, y, H), (x, y, low))); s.d.eq_active[:] = 0; s.run(0.8)
        still = float(np.abs(s.d.cvel[s.m.body(n).id]).max()) < 0.05; w = max([float(np.linalg.norm(s.off(k) - p0[k])) for k in later] or [0.0]); worst = max(worst, w); done += float(np.hypot(*s.off(n)[:2])) > 200 and still and w < 2.0
    t = "the whole job from the state in the clip (levers up, bar loose, one fan)" if clip else "the whole job in order, by one rule"
    return [R(t + ": stages done", done, "of 5", "5", done == 5, min), R(t + ": largest move of a part before its turn", worst, "mm", "< 2.0", worst < 2.0)]


def clip_job(seed): return whole_job(seed, True)


BOTTOM = dict(shroud=30, bar=30, riser=9, fan=9, cage=10)             # lowest point of each part in its seat, mm


# ------------------------------------------------------------------ 7 does a solver setting change the answer?
def solver(seed):
    r = []
    for n in ("riser", "fan", "cage"):
        f = []
        for it in (32, 64, 128): s = Sim(seed, (n,), parts=LEFT[n], iterations=it); f.append(take_out(s, n).top)
        d = 100*(max(f) - min(f))/np.mean(f); r.append(R(f"{n}: force to take it out with 32, 64 and 128 solver iterations differs by", d, "%", "< 1", d < 1))
    return r


def parameters(seed):
    """Ask for another value, get another force: the parameters mean what they say."""
    r = []
    for n, key, part, own in (("riser", "riser_pull_N", "riser", 0.18), ("fan", "fan_plug_N", "fan", 0.13)):
        ask = [(15, 25, 35, 45, 55), (6, 9, 12, 15, 18)][n == "fan"][seed]; s = Sim(seed, (part,), parts=LEFT[part], **{key: float(ask)}); got = take_out(s, part).top - 9.81*own; e = 100*(got/ask - 1); r.append(R(f"{key} set to {'15, 25, 35, 45, 55' if n == 'riser' else '6, 9, 12, 15, 18'}: the force measured, less the weight, is off by", abs(e), "%", "< 25", abs(e) < 25))
    g = (0.2, 0.35, 0.5, 0.75, 1.0)[seed]; s = Sim(seed, parts=LEFT["riser"], riser_guide=g); s.run(0.6, s.pull("riser", (0, 10, 0), "push_riser")); a = s.angle("riser"); want = math.degrees(math.atan(2*g/15)); r.append(R("riser_guide set to 0.2, 0.35, 0.5, 0.75, 1.0: tilt under 10 N sideways", a, "degrees", "grows with it, < 4", a < 4 and a < 0.4 + want)); return r


# geoms that meet, what is between them in the seated server (mm), and the parameter behind it
PAIRS = (("shroud tab in its slot", "shroud_tab_r0", "chassis_slot_r0a", "shroud_slot"), ("shroud skirt to the slot ribs", "shroud_skirt_r", "chassis_slot_r0a", "shroud_side"), ("shroud tab to the side wall", "shroud_tab_r0", "chassis_wall_r", 1.0),
         ("shroud lip over the fan", "shroud_lip", "fan_cap_rear_r", 1.0), ("shroud plate over the riser's front ear", "shroud_plate", "riser_ear", 4.0), ("shroud plate over the bar's front end", "shroud_plate", "bar_holder", 4.0),
         ("bar tongue in the front fork", "bar_tongue", "chassis_fork_a", "bar_fork"), ("bar rear plate in its slots", "bar_plate", "chassis_plate_slot_bf", "bar_slot"), ("bar fingers over the riser's top edge", "bar_finger_front", "riser_strip", 1.0), ("bar front hook under its ledge", "bar_latch_hook", "chassis_latch_ledge", "latch_gap"), ("bar knob tongue under its ledge", "bar_knob_tongue", "chassis_knob_ledge", "latch_gap"),
         ("riser board in its guides", "riser_strip", "chassis_guide_front_a", "riser_guide"), ("riser board to its end stops", "riser_strip", "chassis_guide_front_end", 1.2), ("riser plug to the ends of its socket", "riser_blade", "chassis_riser_end_a", 0.8), ("riser plug between its contacts (pressed)", "riser_blade", "riser_contact_a", -0.35),
         ("fan to the walls of its bay", "fan_body", "cage_middle", "fan_side"), ("fan to the front and rear of its bay", "fan_body", "cage_front", "fan_depth"), ("fan latch hook under its strike", "fan_latch_hook", "cage_strike", "latch_gap"), ("fan plug to the ends of its socket", "fan_blade", "chassis_fan_end_a", 0.8), ("fan plug between its contacts (pressed)", "fan_blade", "fan_contact_a", -0.30),
         ("cage groove on the rail", "cage_groove_ra", "chassis_rail_r", "cage_rail"), ("cage groove floor to the rail", "cage_groove_r", "chassis_rail_r", "cage_side"), ("cage end to the side wall", "cage_groove_rc", "chassis_wall_r", "cage_side"), ("lever hook under its stud", "lever_r_hook2", "chassis_stud_r", "latch_gap"))


def clearances():
    m = mj.MjModel.from_xml_string(S.mjcf()); d = mj.MjData(m); mj.mj_forward(m, d); out = []
    for name, a, b, p in PAIRS: v = 1000*mj.mj_geomDistance(m, d, m.geom(a).id, m.geom(b).id, 0.02, None); want = S.P0[p] if isinstance(p, str) else p; out.append(dict(pair=name, mm=round(v, 2), parameter=p if isinstance(p, str) else "", ok=abs(v - want) < 0.06))
    return out


def step(dt):
    """The same three pulls and holds at another time step."""
    q = dict(dt_ms=dt*1000)
    for n in ("riser", "fan", "cage"):
        s = Sim(0, (n,), parts=LEFT[n], dt=dt); q[n + "_out_N"] = round(take_out(s, n).top, 1); q[n + "_out"] = bool(s.off(n)[2] > START[n])
        s = Sim(0, parts=LEFT[n], dt=dt); s.run(0.8, s.pull(n, (0, 0, 2*S.HOLD_N[n]))); q[n + "_held_mm"] = round(float(s.off(n)[2]), 2)
    s = Sim(0, dt=dt); t = time.time(); s.run(1.0); q["times_real_time_on_one_core"] = round(1/(time.time() - t), 1); return q


def defaults(x):
    """The same file with MuJoCo's own contact settings: solref 0.02 1, solimp 0.9 0.95 0.001, pyramidal cone, impratio 1."""
    x = re.sub(r' solref="[^"]*" solimp="[^"]*" friction', ' friction', x); return x.replace(' solimp="0.9999 0.9999 0.001"', '').replace(' cone="elliptic" impratio="30"', '')


def settings(which):
    """What contact settings alone do to the riser: its force at two speeds, and how long it stands a steady 5 N and 20 N."""
    e = defaults if which == "MuJoCo defaults" else None; q = dict(settings=which)
    for v in (5, 80): s = Sim(0, ("riser",), parts=LEFT["riser"], mu=0.25, extra=e); h = Hand(s, "riser"); s.run(min(3.0, 14/v), h.path((0, 0, 0), (0, 0, 14)), stop=lambda: s.place("push_riser")[2] - S.RISER_Z[2] > 5); q[f"N_at_{v}_mm_s"] = round(h.top, 1)
    for F in (5, 20):
        s = Sim(0, parts=LEFT["riser"], mu=0.25, extra=e); p = s.pull("riser", (0, 0, F)); up = lambda: float(s.place("push_riser")[2] - S.RISER_Z[2]); s.run(4.0, lambda u: p(min(1, 13*u)), stop=lambda: up() > 6); q[f"under_{F}_N"] = f"out after {s.d.time:.1f} s" if up() > 6 else f"still in after 4 s, {up():.2f} mm up"
    return q


def curve(n):
    s = Sim(0, (n,), parts=LEFT[n], mu=0.25); h = take_out(s, n, track=True); k = max(1, len(h.log)//600); return n, h.log[::k]


def where(x):
    """Riser pulled straight up at one point along its top edge, by a wrist that lets it turn: the force it takes."""
    s = Sim(0, parts=LEFT["riser"], mu=0.25); b = s.m.body("riser").id; p = np.array([(x - S.CENTRE["riser"][0])/1000, 0, (S.RISER_Z[2] - S.CENTRE["riser"][2])/1000]); top = [0.0]
    def f(u): w = s.d.xpos[b] + s.d.xmat[b].reshape(3, 3)@p; F = 45*u; q = np.zeros(s.m.nv); mj.mj_applyFT(s.m, s.d, np.array([0, 0, F]), np.zeros(3), w, b, q); s.d.qfrc_applied += q; top[0] = F
    s.run(1.6, f, stop=lambda: s.place("push_riser")[2] - S.RISER_Z[2] > 4.0); return x, round(top[0], 1)


def front_push(seed):
    """The riser put back by a hand at its front grip, 37 mm beside the connector, instead of above it: does it seat?"""
    s = Sim(seed, ("riser",), parts=LEFT["riser"], lift=dict(riser=START["riser"])); a = s.rng.uniform(0, 4*UP); w = s.rng.normal(size=3); w /= np.linalg.norm(w); o = (math.cos(a), math.sin(a)); h = Hand(s, "riser"); s.run((START["riser"] + 5)/60, h.path((*o, START["riser"]), (*o, -5), w)); s.run(0.2, h.path((*o, -5), (*o, -5), w)); low = -h.low; s.d.eq_active[:] = 0; s.run(0.2); return round(float(s.off("riser")[2]), 2), round(low)


CASES = (tilted, pulled, out, half, order, back, side, gripper, whole_job, clip_job, parameters, solver)
def work(i, seed): return CASES[i](seed)


CLEAR = ("shroud_slot", "shroud_side", "bar_fork", "bar_slot", "riser_guide", "fan_side", "fan_depth", "cage_rail", "cage_side")
def seated(seed, n, over): s = put_back(seed, n, **over); return bool(abs(s.off(n)[2]) < 0.1)
def forced(seed, n, over): return round(off_side(seed, n, **over)[1].top, 1)


def sweep():
    """python test_server_strip.py sweep: 20 more seeds for every insertion, then all clearances together at half and one and a half times, and other friction."""
    with ProcessPoolExecutor(3) as pool:
        A = {n: [pool.submit(seated, k, n, {}) for k in range(5, 25)] for n in S.PARTS}
        B = {f: {n: [pool.submit(seated, k, n, {c: f*S.P0[c] for c in CLEAR}) for k in range(10)] for n in S.PARTS} for f in (0.5, 1.5)}
        C = {(mu, n): [pool.submit(forced, k, n, dict(mu=mu)) for k in range(5)] for mu in (0.10, 0.25, 0.40) for n in ("riser", "fan", "cage")}
        out = dict(seated_of_20={n: sum(f.result() for f in q) for n, q in A.items()}, clearances_times={f: {n: sum(k.result() for k in q) for n, q in v.items()} for f, v in B.items()}, force_with_the_hand_4_4_mm_off={f"mu {mu} {n}": max(f.result() for f in q) for (mu, n), q in C.items()})
    print("20 more seeds, seated:", out["seated_of_20"])
    for f, v in out["clearances_times"].items(): print(f"all clearances times {f}, seated of 10:", v)
    for k, v in out["force_with_the_hand_4_4_mm_off"].items(): print("hand 4.4 mm off, friction", k, "comes out at", v, "N")
    json.dump(out, open("tests_sweep.json", "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1:] == ["sweep"]: sweep(); sys.exit()
    t0 = time.time(); only = sys.argv[1:]; pick = [i for i, f in enumerate(CASES) if not only or f.__name__ in only]; rows = {}; extra = {}
    with ProcessPoolExecutor(3) as pool:
        todo = {(i, k): pool.submit(work, i, k) for i in pick for k in range(5)}
        if not only: se = [pool.submit(settings, w) for w in ("this file", "MuJoCo defaults")]; st = [pool.submit(step, d) for d in (0.0005, 0.001, 0.002, 0.004)]; cu = [pool.submit(curve, n) for n in S.PARTS]; fp = [pool.submit(front_push, k) for k in range(5)]; wh = [pool.submit(where, x) for x in (422, 442, 462, 482, 499, 520, 560, 600, 640, 666)]
        for (i, k), f in todo.items():
            for q in f.result(): rows.setdefault(q["name"], []).append(q)
        if not only: extra = dict(time_steps=[f.result() for f in st], contact_settings=[f.result() for f in se], riser_pull_by_place=[f.result() for f in wh], riser_pushed_in_at_its_front_grip=[f.result() for f in fp]); json.dump(dict(curves=dict(f.result() for f in cu), riser_pull_by_place=extra["riser_pull_by_place"]), open("curves.json", "w"))
    res = []
    for n, q in rows.items():
        v = [a["value"] for a in q]; w = max(v) if q[0]["pick"] == "max" else min(v); ok = all(a["ok"] for a in q); res.append(dict(test=n, worst=round(w, 3), all_seeds=[round(a, 3) for a in v], unit=q[0]["unit"], need=q[0]["need"], ok=ok)); print("PASS" if ok else "FAIL", n, "|", round(w, 2), q[0]["unit"], "| need", q[0]["need"], "|", " ".join(f"{a:.2f}" for a in v), flush=True)
    if not only:
        gaps = clearances(); bad = [q["pair"] for q in gaps if not q["ok"]]; res.append(dict(test="clearances in the file are those in the README's table", worst=len(bad), all_seeds=[len(bad)], unit="pairs differ", need="0", ok=not bad)); print("PASS" if not bad else "FAIL", res[-1]["test"], "|", len(bad), "pairs differ of", len(gaps), bad)
        extra["clearances_mm"] = gaps
        for q in gaps: print("   ", q["pair"], q["mm"], q["parameter"])
    for q in extra.get("contact_settings", []) + extra.get("time_steps", []): print("MEASURED", json.dumps(q))
    if extra: print("MEASURED riser put back by its front grip, mm left above the seat and N of push, five seeds:", extra["riser_pushed_in_at_its_front_grip"])
    if extra: print("MEASURED riser pulled at one point of its top edge, x in mm and force in N:", extra["riser_pull_by_place"])
    print(f"{sum(r['ok'] for r in res)} of {len(res)} checks passed, {time.time() - t0:.0f} s")
    if not only: json.dump(dict(mujoco=mj.__version__, seeds=5, passed=sum(r["ok"] for r in res), checks=len(res), results=res, measured=extra), open("tests.json", "w"), indent=1)
    sys.exit(not all(r["ok"] for r in res))
