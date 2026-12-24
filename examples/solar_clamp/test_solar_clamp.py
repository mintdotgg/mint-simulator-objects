"""python test_solar_clamp.py [--quick]: lets the module down, slides it home, turns the bolts, pulls at it, and does it wrong on purpose. Prints PASS or FAIL with value, unit and need, writes tests.json.
--quick leaves out the tolerance table (3 processes, 100 tries for each setting). All forces, times and lengths are simulated in MuJoCo; no real module was measured."""
import json, math, multiprocessing as mp, sys, time
import numpy as np, mujoco as mj
import solar_clamp as sc
P = sc.sizes(); AREA = P["L"]*P["W"]/1e6; R_, NOTES = [], {}; START, HIGH = 20.0, 75.0    # the module comes down START mm beside its place, clear of the open clamps, from HIGH over the rail, and is slid home


def check(n, v, ok, u, need): R_.append(dict(test=n, value=round(float(v), 4), unit=u, need=need, ok=bool(ok))); print("PASS" if ok else "FAIL", n, "|", round(float(v), 4), u, "| need", need, flush=True)


class Rig:
    """The scene and a hand: a six-axis spring and damper that holds the module as suction cups on an arm do. All numbers of the hand are assumptions."""
    def __init__(s, dt=1e-3, **over): s.over = over; s.dt = dt; s.m = mj.MjModel.from_xml_string(sc.mjcf(dt, **over)); s.d = mj.MjData(s.m); s.b = s.m.body("module").id; s.q = s.m.joint("module").qposadr[0]; s.com = s.m.body_ipos[s.b].copy(); s.mu0 = s.m.geom_friction.copy()
    def j(s, n): return s.d.qpos[s.m.joint(n).qposadr[0]]
    def put(s, x=0.0, y=0.0, z=0.0, yaw=0.0, lift=None, park=None):
        mj.mj_resetData(s.m, s.d); h = math.radians(yaw)/2; s.d.qpos[s.q:s.q + 7] = [x/1e3, y/1e3, z/1e3, math.cos(h), 0, 0, math.sin(h)]; sc.set_clamps(s.m, s.d, lift, park, **s.over); mj.mj_forward(s.m, s.d); return s
    def pose(s): x, y, z, w, _, _, k = s.d.qpos[s.q:s.q + 7]; return np.array([x*1e3, y*1e3, z*1e3, math.degrees(2*math.atan2(k, w))])
    def hand(s, at, push=150.0, kz=2e4, tilt=(0, 0)):
        """Force and torque on the module towards the place at = x, y, z mm and yaw in degrees; sideways never more than push. The weight is carried."""
        d, b = s.d, s.b; a = math.radians(at[3]); c, w = math.cos(a), math.sin(a); Rt = np.array([[c, -w, tilt[1]], [w, c, -tilt[0]], [-tilt[1], tilt[0], 1]]); v = np.zeros(6); mj.mj_objectVelocity(s.m, d, mj.mjtObj.mjOBJ_BODY, b, v, 0)
        e = np.array(at[:3])/1e3 + Rt@s.com - d.xipos[b]; F = np.array([2e4, 2e4, kz])*e - 1300*v[3:]; h = math.hypot(F[0], F[1]); F[:2] *= min(1, push/h) if h > 0 else 1; F[2] = np.clip(F[2], -400, 400) + 37.9*9.81
        E = Rt@d.xmat[b].reshape(3, 3).T; r = np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])/2; d.xfrc_applied[b, :3] = F; d.xfrc_applied[b, 3:] = np.array([2000, 2000, 600])*r - np.array([200, 120, 170])*v[:3]
    def free(s, sec, up=0.0, turn=0.0):
        """Nobody holds the module. up: force on its middle, N; turn: moment about the tube, Nm. Returns the range of its height in mm."""
        lo, hi = 1e9, -1e9; s.d.xfrc_applied[:] = 0; s.d.xfrc_applied[s.b, 2] = up; s.d.xfrc_applied[s.b, 3] = turn
        for _ in range(int(sec/s.dt)): mj.mj_step(s.m, s.d); z = s.d.qpos[s.q + 2]*1e3; lo = min(lo, z); hi = max(hi, z)
        return lo, hi
    def place(s, x=0.0, y=0.0, z=0.0, yaw=0.0, push=150.0, tilt=(0, 0), home=True):
        """Lets the module down START mm beside its place, slides it home until it stands against the clamps, and lets go. x, y, z, yaw: how far the hand is wrong. home=False: only lets it down."""
        s.put(START + x, y, HIGH + z, yaw); steps = lambda sec: range(int(sec/s.dt)); a = np.array([START + x, y, HIGH + z, yaw]); low = HIGH + 2; T = low/200
        for k in steps(T + .05): s.hand(a + [0, 0, -low*min(1, k*s.dt/T), 0], push, tilt=tilt); mj.mj_step(s.m, s.d)
        if home:
            T = max(START + x + 8, 1)/100
            for k in steps(T + .4): s.hand(a + [-(START + x + 8)*min(1, k*s.dt/T), 0, -low, 0], push, tilt=tilt); mj.mj_step(s.m, s.d)
        s.free(.3); return s
    def bring(s, force=30.0, sec=.35):
        """Somebody pushes the two end clamps against the frame."""
        q = [s.m.joint(f"holder_{i}").dofadr[0] for i in (3, 4)]
        for _ in range(int(sec/s.dt)): s.d.qfrc_applied[q] = -force; mj.mj_step(s.m, s.d)
        s.d.qfrc_applied[q] = 0
    def tighten(s, which=(1, 2, 3, 4), limit=4.0):
        """The nutrunner: quick until the clamp is near, then slow until the torque limit stops it. Then it is taken off: the thread has to hold alone. Returns seconds, torque and clamp force."""
        t0 = s.d.time; u = [s.m.actuator(f"driver_{i}").id for i in which]; z = [s.m.joint(f"bolt_{i}_down").qposadr[0] for i in which]; v = [s.m.joint(f"bolt_{i}").dofadr[0] for i in which]; still = 0; n = int(.02/s.dt)
        while s.d.time - t0 < limit and still < n:
            s.d.ctrl[u] = np.where(s.d.qpos[z] > .0003, -40, -4); mj.mj_step(s.m, s.d); still = still + 1 if (np.abs(s.d.qvel[v]) < .05).all() else 0
        T = -s.d.actuator_force[u].copy(); s.driver = (s.m.actuator_gainprm.copy(), s.m.actuator_biasprm.copy()); s.d.ctrl[:] = 0; s.m.actuator_gainprm[:] = 0; s.m.actuator_biasprm[:] = 0; return s.d.time - t0, T, np.array([s.head(i) for i in which])
    def driver_back(s):
        if hasattr(s, 'driver'): s.m.actuator_gainprm[:], s.m.actuator_biasprm[:] = s.driver
    def head(s, i):
        f = np.zeros(6); n = s.m.geom(f"bolt_{i}_seat").id
        for k in range(s.d.ncon):
            if n in s.d.contact[k].geom: mj.mj_contactForce(s.m, s.d, k, f); return f[0]
        return 0.0
    def verdict(s, **k): return sc.check_mount(s.m, s.d, **dict(s.over, **k))


def reached(s):
    """Does the module lie where all clamps can take it? The end clamps are pushed against it later, so only their rail counts. Returns the faults."""
    return [f for f in s.verdict(forces=False)["faults"] if f[0] not in ("clamp_open", "clamp_not_fitted")]


# ------------------------------------------------------------------ the tolerance table: one error at a time is fixed, the others are small and random
SETTINGS = [("x", v) for v in (-12, -10, -8, -6, 0, 10, 18, 22, 24, 26, 28)] + [("y", v) for v in (50, 100, 200, 240)] + [("height", v) for v in (-15, -10, -5, 0, 5, 8, 9, 10, 12)] + [("yaw", v) for v in (0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5, 2.0)]
RIG = None


def one_try(a):
    global RIG
    kind, v, seed = a; RIG = RIG or Rig(); s = RIG; r = np.random.default_rng([seed, int(v*100) + 5000, "xyhw".index(dict(x="x", y="y", height="h", yaw="w")[kind])]); sg = r.choice([-1, 1])
    e = dict(x=r.uniform(-1.5, 1.5), y=r.uniform(-5, 5), z=r.uniform(-1, 1), yaw=r.uniform(-.1, .1)); e.update({"x": dict(x=v), "y": dict(y=v*sg), "height": dict(z=v), "yaw": dict(yaw=v*sg)}[kind]); s.m.geom_friction[:, 0] = s.mu0[:, 0]*r.uniform(.7, 1.5)
    s.place(push=r.uniform(120, 180), tilt=r.uniform(-.003, .003, 2), **e); f = reached(s); return kind, v, not f, f[0][0] if f else "", all(q[0] == "not_home" for q in f)


def tolerance(n=100, procs=3):
    J = [(k, v, i) for k, v in SETTINGS for i in range(n)]
    with mp.get_context("fork").Pool(procs) as pool: O = pool.map(one_try, J, chunksize=20)
    T = []
    for k, v in SETTINGS: q = [o for o in O if o[0] == k and o[1] == v]; why = [o[3] for o in q if not o[2]]; T.append(dict(error=k, value=v, tries=len(q), reached=sum(o[2] for o in q), any_grip=sum(o[4] for o in q), why=max(set(why), key=why.count) if why else "")); print(f"  {k:7s}{v:7.2f}  10 mm or more {T[-1]['reached']:4d}/{len(q)}   any grip {T[-1]['any_grip']:4d}/{len(q)}   {T[-1]['why']}", flush=True)
    return T


# ------------------------------------------------------------------ the parts of the test; each returns its checks and what it measured
def corners(s): R = s.d.xmat[s.b].reshape(3, 3); return np.array([s.d.xpos[s.b] + R@np.array([a*P["W"]/2e3, b*P["L"]/2e3, .035]) for a in (-1, 1) for b in (-1, 1)])*1e3


def sink(s): return -min([s.d.contact[k].dist for k in range(s.d.ncon)], default=0)*1e3


def shake(s, sec=2.0):
    """Peak to peak of the four corners in any direction while nobody touches the module, mm."""
    s.d.xfrc_applied[:] = 0; lo = np.full((4, 3), 1e9); hi = -lo
    for _ in range(int(sec/s.dt)): mj.mj_step(s.m, s.d); c = corners(s); lo = np.minimum(lo, c); hi = np.maximum(hi, c)
    return float((hi - lo).max())


def moved(s, a): return float(np.linalg.norm(corners(s) - a, axis=1).max())


def core():
    C, N = [], {}; add = lambda *a: C.append(a); s = Rig(); s.place(y=4, yaw=.2); v = s.verdict(forces=False)["clamps"]; o = min(v[1]["overlap"], v[2]["overlap"])
    add("let down 20 mm beside its place, slid home, let go: the mid clamps reach over the frame by", o, o >= 10 and not reached(s), "mm", ">= 10, installation manual table 4"); add("frame on the rail, the least of four places", min(q["support"] for q in v.values()), min(q["support"] for q in v.values()) >= 15, "mm", ">= 15, table 4")
    a = shake(s); add("lies loose on the rails, 2 s: largest movement of a corner", a, a < .2, "mm peak to peak", "< 0.2")
    s.bring(); t, T, F = s.tighten(); want = P["TORQUE"]/(P["K"]*P["D"])*1e3; add("bolt torque when the driver stops", T.min(), T.min() > 17.9, "Nm", "18, M8 takes 16 to 20"); add("clamp force it gives, the least of four", F.min(), abs(F.min()/want - 1) < .05, "N", f"{want:.0f} +-5 %: torque = 0.25 x 8 mm x force"); N["seconds from open to tight"] = round(t, 2)
    v = s.verdict(); add("check_mount says it is right", len(v["faults"]), v["ok"], "faults", "0"); N["force on the frame under each clamp, N"] = [round(q["force"]) for q in v["clamps"].values()]
    a = shake(s); add("clamped, 2 s: largest movement of a corner", a, a < .2, "mm peak to peak", "< 0.2"); q0 = [s.j(f"bolt_{i}") for i in sc.CLAMPS]; s.free(5.0); a = max(abs(s.j(f"bolt_{i}") - q) for i, q in zip(sc.CLAMPS, q0)); add("driver off for 5 s: a bolt has turned back by", math.degrees(a), math.degrees(a) < .5, "degrees", "< 0.5"); at = corners(s)
    for p, w in ((1500, "what the maker allows for clamps on a tracker"), (2400, "wind class of the data sheet"), (4800, "twice that")): s.free(1.0, p*AREA); a = moved(s, at); add(f"uplift {p} Pa, {p*AREA:.0f} N on the module ({w}): it moves", a, a < .5, "mm", "< 0.5"); N[f"frame still pressed on the rail at {p} Pa, the least of four places, N"] = round(min(rail_force(s)))
    s.free(.3); s.free(1.0, 0, 1416.0); a = moved(s, at); add("wind that turns the module about the tube with 1,416 Nm (rated moment of a public 400 mm mount): it moves", a, a < 1.0, "mm", "< 1"); s.free(.3); up = 0
    for up in range(4000, 9001, 100):
        s.free(.12, up*AREA)
        if max(rail_force(s)) < 1: break
    N["uplift at which the frame leaves the rail, Pa"] = up; s = Rig(); r = np.random.default_rng(3); deep, end = 0.0, 0.0
    for _ in range(10):
        s.put(r.uniform(15, 22), r.uniform(-10, 10), 50, r.uniform(-.2, .2)); q = np.array([1, *r.uniform(-.017, .017, 2), 0]); s.d.qpos[s.q + 3:s.q + 7] = q/np.linalg.norm(q)
        for _ in range(int(1.5/s.dt)): mj.mj_step(s.m, s.d); deep = max(deep, sink(s))
        end = max(end, float(np.abs(corners(s)[:, 2] - 35).max()))
    add("dropped from 50 mm on the rails, ten times, up to 2 degrees askew: deepest overlap of two parts", deep, deep < P["T_FLANGE"], "mm", "< 1.8, the flange of the frame, the thinnest part that touches: nothing goes through"); add("the same, 1.5 s later: a corner is off the height of the rail by", end, end < .2, "mm", "< 0.2"); s.put(); s.free(.2); at = corners(s); s.free(.1, 1500*AREA); a = moved(s, at); add("uplift 1500 Pa for 0.1 s, clamps open, end clamps not fitted: it moves", a, a > 50, "mm", "> 50: an open clamp does not hold")
    s = Rig(K=P["LEAD"]/P["D"]*1.0001, TORQUE=1.8); s.put(lift=1.0, park=0); _, T, F = s.tighten(); at = corners(s); s.free(3.0, 2400*AREA); a = moved(s, at); add("control: the same clamp force on a thread without friction, 2400 Pa for 3 s: it moves", a, a > 1, "mm", "> 1: it is the friction of the thread that holds"); return C, N


def rail_force(s):
    """Force between frame and rail at the four pads, N."""
    f = np.zeros(6); O = dict.fromkeys(("rail_left_near", "rail_left_far", "rail_right_near", "rail_right_far"), 0.0)
    for k in range(s.d.ncon):
        n = [s.m.geom(int(q)).name for q in s.d.contact[k].geom]
        for r in O:
            if r in n and any(q.endswith("_flange") for q in n): mj.mj_contactForce(s.m, s.d, k, f); O[r] += f[0]
    return list(O.values())


def wrong(n=25):
    """Eight ways to mount it, n random variants of each. check_mount has to name exactly what is wrong."""
    C, N = [], {}; r = np.random.default_rng(7); s = Rig(); h = Rig(HOOK=4.5); mu = lambda s: s.m.geom_friction.__setitem__((slice(None), 0), s.mu0[:, 0]*r.uniform(.7, 1.5))
    def seat(s, x, yaw=0.0, which=(1, 2, 3, 4), limit=4.0, lift=1.5): s.driver_back(); mu(s); s.put(x, r.uniform(-20, 20), 0, yaw + r.uniform(-.05, .05), lift, 3 + max(x, 0)); s.bring(sec=.2 + max(x, 0)/100); s.tighten(which, limit); s.free(.1); return s.verdict()
    def let(x): s.driver_back(); mu(s); s.place(x=x, y=r.uniform(-10, 10), yaw=r.uniform(-.1, .1), home=False); return s.verdict()
    cases = [("mounted right", lambda: seat(s, r.uniform(0, .6)), set(), None),
             ("let down too far left, the frame lies on the clamps", lambda: let(r.uniform(-17, -11)), {"frame_on_clamp"}, None),
             ("clamp with a hook too deep for this frame, closed on the glass", lambda: seat(h, r.uniform(0, .3), lift=6.0), {"clamp_on_glass"}, None),
             ("turned by 180 degrees, plus lead on the wrong side", lambda: seat(s, r.uniform(0, .6), 180.0), {"turned"}, None),
             ("not slid home, the clamp holds less than 10 mm", lambda: seat(s, r.uniform(2, 9)), {"not_home"}, None),
             ("not slid home, the clamp closes beside the frame", lambda: seat(s, r.uniform(13, 27), limit=1.0), {"clamp_missed"}, None),
             ("one bolt left loose", lambda: seat(s, r.uniform(0, .6), which=(lambda j: [i for i in sc.CLAMPS if i != j])(r.integers(1, 5))), {"clamp_open"}, 1),
             ("let down too far right, the frame has slipped off the rail", lambda: let(r.uniform(28, 34)), {"off_rail"}, None)]
    for name, f, want, k in cases:
        ok, seen = 0, []
        for _ in range(n): v = f(); got = {q[0] for q in v["faults"]}; good = got == want and (k is None or len(v["faults"]) == k); ok += good; good or seen.append(sorted(got))
        C.append((f"{name}: named rightly", ok, ok == n, f"of {n}", f"{n}"))
        if seen: N[name] = [str(q) for q in seen[:4]]
    return C, N


def swing():
    """The module in the air. Held at two points of one long side it hangs and swings; held by four cups on the glass it stays level. The hand runs at 0.5 m/s and stops in 0.1 s."""
    C, N = [], {}; W = sc.weigh(P); c = W["com"]/1e3; H = {k: np.array(v)/1e3 for k, v in sc.holds(P).items()}; dt = 5e-4
    def fly(names, quat, stop=.1, after=6.0, run=.5):
        q = np.array(quat, float); R = np.zeros(9); mj.mju_quat2Mat(R, q/np.linalg.norm(q)); R = R.reshape(3, 3); mid = sum(H[n] for n in names)/len(names); k = 'solref="0.002 1" solimp="0.99 0.9999 0.00005"'
        hand = '<body name="hand" mocap="true" pos="0 0 3">' + "".join(f'<site name="h_{n}" pos="{sc.g(*(R@(H[n] - mid)))}"/>' for n in names) + "</body>"; m = mj.MjModel.from_xml_string(sc.mjcf(dt, world=hand, extra="".join(f'<connect name="{n}" site1="h_{n}" site2="{n}" {k}/>' for n in names))); d = mj.MjData(m); a = m.joint("module").qposadr[0]; d.qpos[a:a + 3] = np.array([0, 0, 3]) - R@mid; d.qpos[a + 3:a + 7] = q/np.linalg.norm(q)
        sc.set_clamps(m, d); ids = [m.equality(n).id for n in names]; n0 = m.body("module").id; out = []; x = v = 0.0; t1 = .3 + run; acc = .5/.3
        for i in range(int((t1 + stop + after + .5)/dt)):
            t = i*dt - .5; v = 0 if t < 0 else min(.5, acc*t) if t < t1 else max(0, .5 - .5*(t - t1)/stop); x += v*dt; d.mocap_pos[0, 0] = x; mj.mj_step(m, d); F = []
            for e in ids: r = np.flatnonzero((d.efc_type[:d.nefc] == mj.mjtConstraint.mjCNSTR_EQUALITY) & (d.efc_id[:d.nefc] == e)); F.append(d.efc_force[r].copy())
            out.append((t, x, *d.xmat[n0], *np.concatenate(F)))
        return np.array(out), t1 + stop, R
    n = ("edge_a", "edge_b"); u = c - (H["edge_a"] + H["edge_b"])/2; al = math.atan2(u[2], -u[0]); base = np.array([math.cos(-math.pi/4), 0, math.sin(-math.pi/4), 0]); tl = np.array([math.cos(al/2), 0, math.sin(al/2), 0]); q = np.zeros(4); mj.mju_mulQuat(q, base, tl); o, t2, R0 = fly(n, q)
    down = R0.T@np.array([0, 0, -1.0]); ang = np.degrees([math.atan2(*(lambda w: (w[0], -w[2]))(r.reshape(3, 3)@down)) for r in o[:, 2:11]]); f = np.linalg.norm(o[:, 11:].reshape(len(o), 2, 3), axis=2); t = o[:, 0]; still = f[(t > -.2) & (t < 0)].mean(); go = t > t2; pk = f[t > 0].max(); L = float(np.linalg.norm(u)); Ip = W["inertia"][1, 1] + W["mass"]*L*L; T0 = 2*math.pi*math.sqrt(Ip/(W["mass"]*9.81*L))
    A = np.abs(ang[go]).max(); z = [t[i] + dt*ang[i]/(ang[i] - ang[i + 1]) for i in np.flatnonzero(go[:-1] & (ang[:-1]*ang[1:] < 0))]; T = 2*np.mean(np.diff(z)); T1 = T0*(1 + math.radians(A)**2/16); edge = 2*A/57.2958*(P["W"] - 5)
    C.append(("hangs at two points of its long side: time of one swing", T, abs(T/T1 - 1) < .01, "s", f"{T1:.3f} +-1 %, by hand from mass, inertia and centre of mass")); C.append(("hand at rest: force at each of the two points", still, abs(still/(W["mass"]*9.81/2) - 1) < .01, "N", f"{W['mass']*9.81/2:.0f}, half the weight"))
    sw = {run: float(np.abs(np.degrees([math.atan2(*(lambda w: (w[0], -w[2]))(r.reshape(3, 3)@down)) for r in (lambda q: q[0][q[0][:, 0] > q[1], 2:11])(fly(("edge_a", "edge_b"), q, after=1.2, run=run))[::20]])).max()) for run in (.2, .8, 1.1, 1.4, 1.7)}; sw[.5] = float(A); N["swing to each side by the time the hand runs at 0.5 m/s, degrees"] = {k: round(v, 1) for k, v in sorted(sw.items())}
    N["stopped from 0.5 m/s in 0.1 s: swing to each side, degrees"] = round(float(A), 1); N["the same: the lower edge sweeps, mm"] = round(float(edge)); N["the same: largest force at one of the two points, N"] = round(float(pk)); N["curve"] = [[round(float(a), 3), round(float(b), 2), round(float(e), 1)] for a, b, e in zip(t[::40], ang[::40], f.max(1)[::40])]
    n = ("cup_1", "cup_2", "cup_3", "cup_4"); o, t2, _ = fly(n, (1, 0, 0, 0), after=.6); f = o[:, 11:].reshape(len(o), 4, 3); t = o[:, 0]; k = t > 0; N["held level by four cups, the same stop: largest pull on one cup, N"] = round(float(np.abs(f[k][:, :, 2]).max())); N["the same: largest side force on one cup, N"] = round(float(np.hypot(f[k][:, :, 0], f[k][:, :, 1]).max())); C.append(("held level by four cups: pull on each cup at rest", np.abs(f[(t > -.2) & (t < 0)][:, :, 2]).mean(), abs(np.abs(f[(t > -.2) & (t < 0)][:, :, 2]).mean()/(W["mass"]*9.81/4) - 1) < .01, "N", f"{W['mass']*9.81/4:.0f}, a quarter of the weight")); return C, N


def files():
    """The delivered solar_clamp.xml, as it is: opened from its key "tight", nobody touches it."""
    m = mj.MjModel.from_xml_path("solar_clamp.xml"); d = mj.MjData(m); mj.mj_resetDataKeyframe(m, d, m.key("tight").id); mj.mj_forward(m, d); b = m.body("module").id; a = d.xpos[b].copy()
    for _ in range(2000): mj.mj_step(m, d)
    v = sc.check_mount(m, d); f = min(q["force"] for q in v["clamps"].values()); return [("the file solar_clamp.xml, opened at its key tight, after 2 s: least force of a clamp on the frame", f, v["ok"] and f > 3900, "N", "> 3900 and no fault"), ("the same: the module has moved", np.linalg.norm(d.xpos[b] - a)*1e3, np.linalg.norm(d.xpos[b] - a) < 5e-5, "mm", "< 0.05")], {}


def steps():
    """The same scene at five time steps."""
    C, T = [], []
    for dt in (2e-4, 5e-4, 1e-3, 2e-3, 4e-3):
        s = Rig(dt); s.put(); s.free(.3); a = shake(s, 1.0); s.put(lift=1.5, park=0); _, _, F = s.tighten(limit=9.0); b = shake(s, 1.0); deep = sink(s); at = corners(s); t0 = time.time(); s.free(1.0, 2400*AREA); w = time.time() - t0; T.append(dict(step_ms=dt*1e3, loose_mm=round(a, 4), clamped_mm=round(b, 4), clamp_N=round(float(F.min())), sink_mm=round(deep, 3), uplift_2400_mm=round(moved(s, at), 3), faster_than_real_time=round(1/w, 1)))
    for q in T: print("  ", q, flush=True)
    q = T[2]; C.append(("time step 1 ms: largest movement of a corner at rest, loose and clamped", max(q["loose_mm"], q["clamped_mm"]), max(q["loose_mm"], q["clamped_mm"]) < .2, "mm", "< 0.2")); return C, {"time steps": T}


def run(a): t = time.time(); c, n = globals()[a](); return a, c, n, time.time() - t


if __name__ == "__main__":
    t0 = time.time(); only = [a for a in sys.argv[1:] if not a.startswith("-")] or ["core", "wrong", "swing", "steps", "files"]
    with mp.get_context("fork").Pool(3) as pool:
        for a, c, n, t in pool.imap_unordered(run, [a for a in only if a != "table"]):
            print(f"-- {a}, {t:.0f} s"); [check(*q) for q in c]; NOTES.update(n); [print("   ", k, ":", v) for k, v in n.items() if k not in ("curve", "time steps")]
    if "table" in only or (len(sys.argv) == 1):
        T = NOTES["tolerance"] = tolerance(); g_ = lambda k: [q["value"] for q in T if q["error"] == k and q["reached"] == q["tries"]]
        for k, need, u in (("x", 12, "mm"), ("height", 8, "mm"), ("yaw", .2, "degrees")): v = g_(k); wide = max(v) - min(v) if k != "yaw" else max(v, default=0); check(f"let down wrong in {k}, all 100 tries reach the clamps: " + (f"from {min(v):g} to {max(v):g}, a window of" if k != "yaw" else "up to"), wide, wide >= need, u, f">= {need}")
    n = sum(r["ok"] for r in R_); print(f"{n}/{len(R_)} passed in {time.time() - t0:.0f} s"); json.dump(dict(mujoco=mj.__version__, passed=n, tests=len(R_), results=R_, measured=NOTES), open("tests.json" if len(sys.argv) == 1 else "tests_part.json", "w"), indent=1); sys.exit(n != len(R_))
