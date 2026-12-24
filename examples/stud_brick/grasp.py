"""grasp.py: a two-finger gripper takes the brick by its long sides or by its studs; the brick's collision shape is one box, one convex hull, or the true shape.
How much pull and twist does each grasp stand? Offsets from a seed, three friction values, two kinds of pad. python grasp.py [first seed] [seeds]  writes grasp.json"""
import json, math, sys, numpy as np, mujoco as mj, stud_brick as sb
SQUEEZE = 20.0                # N on each finger: a choice
PAD_W, PAD_H, PAD_T = 25.0, 40.0, 5.0   # mm. An assumption
TRAVEL, PAD_K = 12.9, 0.4     # sprung pad, mm and N/mm. Travel read from fig. 12: their simulated jaws stand 6 mm apart with a 31.8 mm brick in hand, 12.9 mm a side. The spring is a choice
SWITCH = 25.4/2               # over the studs the brick is 25.4 mm wide: pads that give more than half of it let the jaws shut before they bear, and only the spring presses
MU = (0.30, 0.45, 0.60)       # pad on brick. Above 25/31.8 = 0.79 stiff pads wedge the brick on two opposite corners, whatever its shape: another experiment
S = sb.SIZE[16]


LONG = ("ends", "studs_long")  # the gripper turned by 90 degrees: it closes along the brick


def scene(shape, pad, mu, off, z_tip, long=False, travel=None):
    """off: dx, dy (mm), yaw (rad) of the brick on the table; z_tip: lower edge of the pads over the table, mm; long: the brick lies turned by 90 degrees."""
    TR = travel or TRAVEL; b = sb.Brick(16, shape=shape); half = S["L" if long else "W"]/2 + 3.5; off = (*off[:2], off[2] + (math.pi/2 if long else 0)); c = z_tip + PAD_H/2; f = lambda *v: sb.g(*(x/1000 for x in v)); J = ""
    for sg, n in ((-1, "l"), (1, "r")):
        ax = f"0 {-sg} 0"; spring = f'<joint name="pad_{n}" type="slide" axis="0 {sg} 0" range="0 {TR/1000}" stiffness="{PAD_K*1000}" damping="4" solreflimit="0.002 1" solimplimit="0.99 0.999 0.0001"/>' if pad == "sprung" else ""
        J += f'''
    <body name="jaw_{n}" pos="{f(0, sg*half, c)}"><inertial mass="0.1" pos="0 0 0" diaginertia="1e-4 1e-4 1e-4"/><joint name="jaw_{n}" type="slide" axis="{ax}" range="0 {half/1000:.6g}" damping="150" solreflimit="0.002 1"/>
      <geom type="box" size="{f(PAD_W/2, 2, PAD_H/2)}" pos="{f(0, sg*(PAD_T + TR + 3), 0)}" class="look" material="jaw"/>
      <body name="pad_{n}"><inertial mass="0.02" pos="0 0 0" diaginertia="1e-5 1e-5 1e-5"/>{spring}
        <geom name="pad_{n}" type="box" size="{f(PAD_W/2, PAD_T/2, PAD_H/2)}" pos="{f(0, sg*PAD_T/2, 0)}" material="pad" priority="2" condim="3" friction="{mu} 0.0001 0.00001" solref="0.002 1" solimp="0.99 0.999 0.0001"/></body></body>'''
    table = '<body name="table" mocap="true"><geom name="table" type="box" size="0.12 0.09 0.01" pos="0 0 -0.01" material="floor" friction="0.35 0.0001 0.00001" solref="0.002 1" solimp="0.99 0.999 0.0001"/></body>'
    after = f'\n  <equality><joint joint1="jaw_l" joint2="jaw_r" solref="0.002 1"/></equality>\n  <contact><exclude body1="pad_l" body2="pad_r"/></contact>\n  <actuator><motor joint="jaw_l" gear="1" ctrlrange="0 100"/><motor joint="jaw_r" gear="1" ctrlrange="0 100"/></actuator>'
    return sb.world(b, lambda: b.body("a", (off[0], off[1], 0), (0, 0, off[2])) + "\n    " + table + J, floor=False, after=after)


def offsets(seed, grasp):
    r = np.random.default_rng(1000 + seed); dx, dy, yaw = r.uniform(-8, 8), r.uniform(-2, 2), math.radians(r.uniform(-5, 5)); u = r.uniform()
    return (dx, dy, yaw), (S["H"] + 0.3 + 1.7*u if grasp.startswith("studs") else 4.0 + 5.0*u)


def run(shape, pad, grasp, mu, seed, travel=None, trace=None):
    """Close, lower the table by 30 mm, then load the held brick. Pull: lost when it has slid 5 mm. Twist: lost when it has turned 5 degrees."""
    off, zt = offsets(seed, grasp); long = grasp in LONG; m = mj.MjModel.from_xml_string(scene(shape, pad, mu, off, zt, long, travel)); d = mj.MjData(m); dt = m.opt.timestep; b = m.body("a").id; q = m.joint("a").qposadr[0]
    d.ctrl[:] = SQUEEZE
    for _ in range(int((0.40 if pad == "sprung" else 0.20)/dt)): mj.mj_step(m, d)                       # close
    for i in range(int(0.25/dt)): d.mocap_pos[0][2] = -0.03*(i + 1)*dt/0.25; mj.mj_step(m, d)            # the table goes 30 mm down: the same as a lift
    for _ in range(int(0.10/dt)): mj.mj_step(m, d)
    gap = 2*(S["L" if long else "W"]/2 + 3.5) - 2000*d.qpos[m.joint("jaw_l").qposadr[0]]; o = dict(shape=shape, pad=pad, grasp=grasp, mu=mu, seed=seed, travel=(travel or TRAVEL) if pad == "sprung" else 0, held=bool(d.qpos[q + 2] > -0.004), gap=round(float(gap), 2), pull=0.0, twist_z=0.0, twist_y=0.0)
    f = np.zeros(6); N = 0.0
    for i in range(d.ncon):
        if "pad_l" in [m.geom(int(x)).name for x in d.contact[i].geom]: mj.mj_contactForce(m, d, i, f); N += f[0]
    o["normal"] = round(float(N), 2)
    if not o["held"]: return o
    for n in "lr": m.dof_damping[m.joint("jaw_" + n).dofadr[0]] = 15.0                                   # closed: from here on the jaws follow without holding back
    S0 = mj.mjtState.mjSTATE_INTEGRATION; st = np.zeros(mj.mj_stateSize(m, S0)); mj.mj_getState(m, d, st, S0)
    for name, top, T in (("pull", 2*mu*SQUEEZE*1.4, 1.0), ("twist_z", 1500.0, 2.0), ("twist_y", 1000.0, 2.0)):
        mj.mj_setState(m, d, st, S0); mj.mj_forward(m, d); p0 = d.xipos[b].copy(); R0 = d.xmat[b].reshape(3, 3).copy(); o[name] = top; n = int(T/dt)
        for i in range(n):
            L = top*(i + 1)/n; w = d.xfrc_applied[b]; w[:] = 0; r = -d.xipos[b]
            if name == "pull": w[2] = -L; w[3], w[4] = -r[1]*L, r[0]*L                                   # in line with the middle of the gripper
            else: w[5 if name == "twist_z" else 4] = L/1000
            mj.mj_step(m, d); move = 1000*(p0[2] - d.xipos[b][2]); ang = math.degrees(math.acos(max(-1, min(1, (np.trace(R0.T@d.xmat[b].reshape(3, 3)) - 1)/2))))
            if trace is not None: trace.append((name, L, move if name == "pull" else ang))
            if (move > 5.0 if name == "pull" else ang > 5.0): o[name] = round(float(L), 2); break
    return o


def job(a): return run(*a)


def sweep(first=0, seeds=20, procs=3):
    """The comparison (three shapes, two pads, two grasps, three frictions), then at friction 0.45 the travel on both sides of the switch and the gripper turned by 90 degrees."""
    from multiprocessing import Pool
    K = range(first, first + seeds); J = [(s, p, h, u, k) for s in ("box", "hull", "true") for p in ("stiff", "sprung") for h in ("sides", "studs") for u in MU for k in K]
    J += [(s, "sprung", h, 0.45, k, t) for s in ("box", "true") for t in (8.0, 10.9, 12.5, 14.0) for h in ("sides", "studs") for k in K] + [("true", p, h, 0.45, k) for p in ("stiff", "sprung") for h in LONG for k in K]
    with Pool(procs) as P: return P.map(job, J, chunksize=8)


def table(R):
    keys = []; [keys.append(k) for k in ((x["pad"], x["travel"], x["shape"], x["grasp"], x["mu"]) for x in R) if k not in keys]
    print(f"{'pads':14}{'shape':6}{'grasp':11}{'mu':>4} | {'held':>5} | {'on the pad N':>12} | {'pull N: median (min to max)':>28} | {'twist, vertical axis, N mm':>27} | {'twist, closing axis, N mm':>27}")
    for k in keys:
        r = [x for x in R if (x["pad"], x["travel"], x["shape"], x["grasp"], x["mu"]) == k]; c = lambda n, d=0: "{:.{d}f} ({:.{d}f} to {:.{d}f})".format(np.median([x[n] for x in r]), min(x[n] for x in r), max(x[n] for x in r), d=d)
        print(f"{k[0] + (f' {k[1]} mm' if k[1] else ''):14}{k[2]:6}{k[3]:11}{k[4]:4} | {sum(x['held'] for x in r):2}/{len(r):2} | {np.median([x['normal'] for x in r]):12.1f} | {c('pull', 1):>28} | {c('twist_z'):>27} | {c('twist_y'):>27}")


if __name__ == "__main__":
    import time; t = time.time(); a = [int(x) for x in sys.argv[1:]] or [0, 20]; R = sweep(*a); table(R); json.dump(R, open("grasp.json", "w"), separators=(",", ":")); print(round(time.time() - t), "s")
