"""python test_rolling_door.py [--quick]: what the door does under load, in MuJoCo. Five sizes, three seeds each. Prints PASS or FAIL with value, unit and need, writes tests.json, exits 1 on a failure.
Limits: [U] UFGS 08 33 23, 2.2.3.2 and 2.2.4: 110 N (25 lbf) at the bar of a push-up door, 156 N (35 lbf) at the hand chain. [B] brochure p.6: wind load 20 psf = 958 Pa. EN 12453 as quoted in DHF TS 013-1: 400 N at the
moment of contact, 150 N after 0.75 s. Everything else is our own need."""
import json, math, sys, time, multiprocessing as mp, numpy as np, mujoco as mj, rolling_door as rd

SIZES = [(1219, 2134, "face", "auto"), (2438, 2438, "face", "auto"), (3048, 3048, "face", "auto"), (3658, 4267, "jambs", "auto"), (6096, 4877, "face", "flat67")]
WIND, PEAK, STATIC, PUSH, PULL = 958.0, 400.0, 150.0, 110.0, 156.0


def world(door, more="", t=200):
    """The door in a wall with its opening, on a floor."""
    W, H = door.W/2000, door.H/1000; t = t/2000; top = H + 1.2; b = lambda n, c, h: f'<geom name="{n}" type="box" pos="{c[0]:.5g} {c[1]:.5g} {c[2]:.5g}" size="{h[0]:.5g} {h[1]:.5g} {h[2]:.5g}" rgba="0.86 0.86 0.84 1"/>'
    wall = '<geom name="floor" type="plane" size="20 20 0.1" rgba="0.75 0.75 0.74 1"/>' + b("wall_l", (-W - 0.75, t, top/2), (0.75, t, top/2)) + b("wall_r", (W + 0.75, t, top/2), (0.75, t, top/2)) + b("wall_top", (0, t, H + 0.6), (W, t, 0.6))
    return door.mjcf().replace("  </worldbody>", wall + more + "\n  </worldbody>", 1)


def ramp(u, L, v):
    """Smooth way of a hand: speeds up and slows down within 1 s. Distance and speed at time u for a way of length L."""
    v = min(v, math.sqrt(L*v)); a = v/1.0; T = L/v + 1.0
    if u < 1: return a*u*u/2, a*u
    if u < T - 1: return a/2 + v*(u - 1), v
    if u < T: w = T - u; return L - a*w*w/2, a*w
    return L, 0.0


class Sim:
    def __init__(s, door, more="", x=0.0):
        s.door = door; s.m = mj.MjModel.from_xml_string(world(door, more)); s.d = mj.MjData(s.m); s.dof = {s.m.joint(i).name: int(s.m.joint(i).dofadr[0]) for i in range(s.m.njnt)}; s.adr = {s.m.joint(i).name: int(s.m.joint(i).qposadr[0]) for i in range(s.m.njnt)}; s.put(x)
        s.kind = [("door" if (s.m.geom(g).name or "x").split("_")[0] in ("bar", "curtain", "edge", "grip") else "") for g in range(s.m.ngeom)]
    x = property(lambda s: s.d.qpos[s.adr["door"]]); v = property(lambda s: s.d.qvel[s.dof["door"]])

    def put(s, x):
        for n, q in s.door.at(x*1000).items(): s.d.qpos[s.adr[n]] = q if n in ("barrel", "chain_wheel") else q/1000
        mj.mj_forward(s.m, s.d)

    def run(s, sec, f=None):
        for _ in range(int(sec/s.m.opt.timestep)):
            if f: s.d.qfrc_applied[:] = 0; f()
            mj.mj_step(s.m, s.d)
        assert np.isfinite(s.d.qpos).all()

    def hand(s, to, speed, where=0):
        """A person at one lifting handle, or at the chain. Follows a smooth speed; returns the largest force of that hand after a 0.1 s filter, N."""
        chain = s.door.operate == "chain"; x0, L, sg, t0, top, low = s.x, abs(to - s.x), np.sign(to - s.x), s.d.time, 0.0, 0.0; M = s.door.inertia; q = np.zeros(s.m.nv)
        while s.d.time - t0 < L/speed + 1.8:
            z, vz = ramp(s.d.time - t0, L, speed); F = float(np.clip(60*M*(x0 + sg*z - s.x) + 14*M*(sg*vz - s.v), -4000, 4000)); s.d.qfrc_applied[:] = 0
            if chain: N = F/s.door.ratio; s.d.qfrc_applied[s.dof["chain_wheel"]] = N*s.door.p["wheel_r"]/1000
            else: N = F; q[:] = 0; mj.mj_applyFT(s.m, s.d, np.array([0, 0, F]), np.zeros(3), s.d.site(f"grip_{where}").xpos.copy(), s.m.body("bar").id, q); s.d.qfrc_applied += q
            low += (N - low)*s.m.opt.timestep/0.1; top = max(top, abs(low)); mj.mj_step(s.m, s.d)
        s.d.qfrc_applied[:] = 0; return top

    def force(s, a, b):                                               # force between two groups of geoms, N
        f = np.zeros(6); F = 0.0
        for i in range(s.d.ncon):
            c = s.d.contact[i]
            if {bool(a(c.geom1)), bool(a(c.geom2))} == {True, False} and (b(c.geom1) or b(c.geom2)): mj.mj_contactForce(s.m, s.d, i, f); F += abs(f[0])
        return F


def check_door(door, seed):
    """All checks for one door and one seed: [(name, value, unit, need, ok)]."""
    r = np.random.default_rng(seed); R = []; add = lambda n, v, u, need, ok: R.append((n, float(v), u, need, bool(ok))); S = door.S/1000; op = Sim(door); m = op.m
    name = lambda g: m.geom(g).name or ""; k = dict(slat=door.slat, mount=door.mount)
    # 1 left somewhere, it stays there
    x = r.uniform(0.15, 0.9)*S; op.put(x); op.run(5); add("left anywhere, it stays there for 5 s", 1000*abs(op.x - x), "mm of drift", "< 1", abs(op.x - x) < 1e-3)
    # 2, 3 by hand: up, down; friction 0.7 to 1.4 times the nominal value
    lim = PULL if door.operate == "chain" else PUSH; unit = "N at the " + ("chain" if door.operate == "chain" else "handle"); fr = m.dof_frictionloss[op.dof["door"]].copy(); m.dof_frictionloss[op.dof["door"]] = fr*r.uniform(0.7, 1.4); sp = r.uniform(0.15, 0.25); g = int(r.integers(2))
    motor = door.operate == "motor"; mv = door.p["motor_speed"]
    def go(to):                                                       # a door with an operator: its motor runs to an end and stops there
        op.d.ctrl[0] = np.sign(to - op.x)*mv; op.run(abs(to - op.x)/mv + 4 + mv*door.inertia/door.p["motor_push"]); op.d.ctrl[0] = 0; return 0.0
    op.put(0)
    if motor: m.dof_frictionloss[op.dof["door"]] = fr*r.uniform(0.7, 1.2); go(S); add("the motor opens it", 1000*(S - op.x), "mm below the top", "< 5", S - op.x < 0.005)
    else: F = op.hand(S + 0.01, sp, g); add("opens by hand, " + unit, F, "N", f"<= {lim:g}", F <= lim and op.x > S - 0.005)
    op.run(1); add("open, it stays open", 1000*(S - op.x), "mm below the top", "< 5", S - op.x < 0.005)
    if motor: go(0); add("the motor closes it", 1000*op.x, "mm above shut", "< 5", op.x < 0.005)
    else: F = op.hand(-0.01, sp, g); add("closes by hand, " + unit, F, "N", f"<= {lim:g}", F <= lim and op.x < 0.005)
    m.dof_frictionloss[op.dof["door"]] = fr
    # 4 the parts move together, and the curtain has no hole at any height: rays through the solid curtain and through the visible slats
    op.put(0); worst = 0.0
    def follow():
        nonlocal worst
        op.d.qfrc_applied[op.dof["door"]] = 1.6*door.fric + 40; op.d.ctrl[:] = mv if motor else 0; worst = max(worst, max(abs(op.d.qpos[op.adr[n]] - v/1000) for n, v in door.at(op.x*1000).items() if n.startswith(("panel", "slats"))))
    op.run(3, follow); op.d.qfrc_applied[:] = 0; op.d.ctrl[:] = 0; add("panels and slats follow the bar", 1000*worst, "mm apart at most", "< 5", worst < 0.005)
    holes = n = 0; gid = np.zeros(1, np.int32); y0 = door.Y0/1000 - 1.5
    for x in np.linspace(0, 0.97, 12)*S:
        op.put(x); lo = x + (rd.GAP + 4)/1000; hi = (door.zb - 3)/1000
        for z in np.linspace(lo, hi, 60):
            for grp in (3, 2):
                gg = np.zeros(6, np.uint8); gg[grp] = 1; px = r.uniform(-0.95, 0.95)*door.x0/1000; dist = mj.mj_ray(m, op.d, np.array([px, y0, z]), np.array([0, 1.0, 0]), gg, 1, -1, gid); n += 1; holes += dist < 0 or dist > (door.yc + 60)/1000 - y0
    add("no hole in the curtain, solid or visible, 12 heights", holes, f"of {n} rays go through", "0", holes == 0)
    # 5 end stops: a hard shove at both ends
    over = 0.0
    for sign, x in ((1, 0.8*S), (-1, 0.2*S)):
        op.put(x); op.d.qvel[:] = 0
        def shove(): op.d.qfrc_applied[op.dof["door"]] = sign*(door.fric + 3*door.inertia); op.d.ctrl[:] = 99*sign
        for _ in range(10): op.run(0.2, shove); over = max(over, op.x - S, -op.x)
    op.d.qfrc_applied[:] = 0; op.d.ctrl[:] = 0; add("shoved against both ends at 3 m/s2, it stops there", 1000*over, "mm past the end", "< 8", over < 0.008)
    # 6 wind on the whole curtain, from both sides, then it must still open
    side = 0.0; Wd = WIND*2*door.end/1000*door.h/1000; op.put(0); op.d.qvel[:] = 0; P0 = {n: op.d.body(n).xpos.copy() for n in door.bodies if n.startswith(("leaf", "bar", "panel"))}
    for sign in (1, -1):
        for n in P0: op.d.xfrc_applied[m.body(n).id, 1] = sign*Wd/len(P0)
        op.run(1); side = max(side, max(np.abs(op.d.body(n).xpos - p)[:2].max() for n, p in P0.items()))
    op.d.xfrc_applied[:] = 0; F = go(0.3*S) if motor else op.hand(0.3*S, sp, g); add(f"wind of {WIND:g} Pa from both sides", 1000*side, "mm out of the guides", "< 1", side < 1e-3 and F <= lim and op.x > 0.25*S)
    # 7 a cart runs into the shut door
    for sgn in (-1, 1):
        px = r.uniform(-0.5, 0.5)*max(door.w/1000 - 0.8, 0); yaw = r.uniform(-0.3, 0.3); yc = door.yc/1000; c = Sim(door, f'<body name="cart" pos="{px:.4f} {yc + sgn*0.9:.4f} 0.2" euler="0 0 {yaw:.4f}"><freejoint name="cart"/><geom name="cart" type="box" size="0.3 0.35 0.15" mass="150" friction="0.02 0.001 0.0001" priority="1" solref="0.005 1"/></body>'); c.d.qvel[c.dof["cart"] + 1] = -sgn; far = 9.0; peak = 0.0; ic = c.m.geom("cart").id; bc = c.m.body("cart").id
        for _ in range(1000): mj.mj_step(c.m, c.d); Rm = c.d.geom_xmat[ic].reshape(3, 3); ext = np.abs(Rm[1])@c.m.geom_size[ic]; far = min(far, sgn*(c.d.xpos[bc][1] - yc) - ext); peak = max(peak, c.force(lambda g: g == ic, lambda g: c.kind[g] == "door"))
        into = max(0, door.depth/2000 - far); add("a 150 kg cart hits the shut door at 1 m/s, from both sides", 1000*into, "mm into the curtain", "< 10", into < 0.010 and peak > 0); add("the same: the door stays shut", 1000*c.x, "mm", "< 5", c.x < 0.005)
    # 8 the motor closes on something that stands in the way
    md = rd.Door(door.W, door.H, operate="motor", **k); lim_z = {"pallet": (0.6095, 0.508, 0.070, 22), "robot": (0.30, 0.40, 0.175, 60)}
    held = []
    for what, (a, b, hz, kg) in lim_z.items():
        a = min(a, 0.42*door.w/1000); px = r.uniform(-0.5, 0.5)*max(door.w/1000 - 2.2*a, 0); py = door.yc/1000 + r.uniform(-0.5, 0.5)*b; c = Sim(md, f'<body name="thing" pos="{px:.4f} {py:.4f} {hz + 0.001:.4f}" euler="0 0 {r.uniform(-0.2, 0.2):.4f}"><freejoint name="thing"/><geom name="thing" type="box" size="{a} {b} {hz}" mass="{kg}" friction="0.6 0.005 0.0001"/></body>', x=0.55*S)
        it = c.m.geom("thing").id; c.d.ctrl[0] = -md.p["motor_speed"]; f = []; hit = None; n = int((0.55*S/0.2 + 5)/0.002)
        for i in range(n):
            mj.mj_step(c.m, c.d); q = c.force(lambda g: g == it, lambda g: c.kind[g] == "door"); f.append(q); hit = i if hit is None and q > 1 else hit
            if hit is not None and i > hit + 1700: break
        f = np.array(f); edge = c.d.body("edge").xpos[2]; ok = hit is not None and abs(edge - 2*hz) < 0.012; peak = f.max(); late = f[hit + 1000:].mean() if hit is not None else 1e9
        add(f"closing on a {what}, it stops on top", 1000*(edge - 2*hz), "mm above it", "-12 to 12", ok); add(f"closing on a {what}: force at contact", peak, "N", f"<= {PEAK:g}", 0 < peak <= PEAK); held.append(late)
        c.d.qpos[c.adr["thing"] + 1] += 3; c.d.qvel[:] = 0; c.run(2*hz/0.2 + 2.5); add(f"{what} taken away, it closes", 1000*c.x, "mm from shut", "< 5", c.x < 0.005)
    add("the motor keeps pushing on it", max(held), "N", "< 400", max(held) < PEAK)
    a, b, hz, kg = lim_z["robot"]; c = Sim(md, f'<body name="thing" pos="0 {door.yc/1000:.4f} {hz + 0.001:.4f}"><freejoint name="thing"/><geom name="thing" type="box" size="{a} {b} {hz}" mass="{kg}" friction="0.6 0.005 0.0001"/></body>', x=0.55*S); it = c.m.geom("thing").id; v = -md.p["motor_speed"]; hit = None; f = []
    for i in range(int((0.55*S/0.2 + 4)/0.002)):                      # the edge as a sensor: pressed by 5 mm, the operator reverses
        if c.d.qpos[c.adr["edge"]] > 0.005 and v < 0: v = -v
        c.d.ctrl[0] = v; mj.mj_step(c.m, c.d); q = c.force(lambda g: g == it, lambda g: c.kind[g] == "door"); f.append(q); hit = i if hit is None and q > 1 else hit
        if hit is not None and i > hit + 1000: break
    late = max(f[hit + 375:]) if hit is not None else 1e9; add("with the edge as a switch: force from 0.75 s on", late, "N", f"<= {STATIC:g}", late <= STATIC and v > 0)
    # 9 open means open: a box as large as the clear opening goes through; with the door 60 mm lower it must not
    a, h = door.w/2000 - 0.005, door.h/2000 - 0.005; c = Sim(door, f'<body name="box" mocap="true" pos="0 -3 {h + 0.002:.5f}"><geom name="box" type="box" size="{a:.5f} 0.4 {h:.5f}" mass="1"/></body>'); ib = c.m.geom("box").id; hits = []
    for x in (S, S - 0.06):
        c.put(x); k_ = 0
        for y in np.linspace(-1.6, 1.6, 81): c.d.mocap_pos[0, 1] = y; mj.mj_forward(c.m, c.d); k_ += sum(1 for i in range(c.d.ncon) if ib in (c.d.contact[i].geom1, c.d.contact[i].geom2) and "floor" not in (c.m.geom(c.d.contact[i].geom1).name, c.m.geom(c.d.contact[i].geom2).name))
        hits.append(k_)
    add(f"open: a box 10 mm smaller than the clear opening goes through", hits[0], "contacts", "0", hits[0] == 0); add("60 mm lower: the same box must touch", hits[1], "contacts", "> 0", hits[1] > 0)
    # 10 nothing touches the hood: solid parts, and the true spiral of slats on the barrel
    op.put(0); mov = [g for g in range(m.ngeom) if name(g).split("_")[0] in ("bar", "curtain", "edge", "grip")]; fix = [g for g in range(m.ngeom) if name(g).split("_")[0] in ("hood", "plate", "guide", "wall", "jamb")]; near = 9.0
    for x in np.linspace(0, S, 25):
        op.put(x)
        for a_ in mov: near = min(near, min(mj.mj_geomDistance(m, op.d, a_, b_, 0.05, None) for b_ in fix))
    add("solid parts to hood, plates, guides and wall", 1000*near, "mm at the closest", "> 2", near > 0.002); gap = min(coil_gap(door, x) for x in np.linspace(0, door.S, 60)); add("the real coil to the hood", gap, "mm at the closest", "> 5", gap > 5)
    return R


def coil_gap(door, x):
    """Smallest distance, mm, from the wound slats (true path, half the slat depth taken off) to the inside of the hood and to the wall."""
    y, z, _ = door.path(x, np.arange(0, door.len - (0 if x < 0 else 0), door.pitch/3)); w = z > door.zb + 12; y, z = y[w], z[w]; rho = (door.zt - door.zb)/2; top = door.zt - z; wall = door.Y0 - y
    front = np.where(y < door.yf + rho, rho - np.hypot(y - door.yf - rho, z - door.zb - rho), 1e3) if door.mount == "face" else y - door.yf; low = np.where(y < door.yc - door.depth/2 - 24, z - door.zb, 1e3)
    return float(min(top.min(), wall.min(), front.min(), low.min()) - door.depth/2)


def speed(door):
    s = Sim(door); t = time.perf_counter(); s.run(4); return int(2000/(time.perf_counter() - t))


def one(job): (w, h, mo, sl), seed = job; return job, check_door(rd.Door(w, h, mo, sl), seed)


def main(quick=False):
    jobs = [(z, s) for z in SIZES for s in range(1 if quick else 3)]; seen = {}
    with mp.Pool(3) as p:
        for job, R in p.imap_unordered(one, jobs):
            for n, v, u, need, ok in R: seen.setdefault((n, u, need), []).append((v, ok, job))
    out = []
    for (n, u, need), L in seen.items():
        bad = [j for v, ok, j in L if not ok]; vs = [v for v, _, _ in L]; w = min(vs) if need.startswith(">") else max(vs, key=abs); ok = not bad; out.append(dict(test=n, runs=len(L), worst=round(w, 3), unit=u, need=need, ok=ok)); print("PASS" if ok else "FAIL", n, "|", len(L), "runs, worst", round(w, 2), u, "| need", need, "" if ok else f"| failed in {bad[:4]}", flush=True)
    sp = {f"{z[0]}x{z[1]}": speed(rd.Door(*z)) for z in SIZES}; print("MEASURED steps per second on one core, 2 ms each:", sp)
    json.dump(dict(mujoco=mj.__version__, sizes=[list(z) for z in SIZES], seeds=1 if quick else 3, results=out, steps_per_second=sp), open("tests.json", "w"), indent=1); n = sum(o["ok"] for o in out); print(f"{n}/{len(out)} checks passed, {sum(o['runs'] for o in out)} runs"); return n == len(out)


if __name__ == "__main__": sys.exit(not main("--quick" in sys.argv))
