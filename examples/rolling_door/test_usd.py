"""python test_usd.py [--quick]: the USD files in PhysX, the engine of Isaac Sim, at Isaac Sim's own 60 steps a second. Runs on any CPU, Isaac Sim is not needed:
pip install usd-core ovphysx physx-usd-schemas newton-usd-schemas
Five sizes, three seeds. The door is placed in the scene by reference, moved and turned by 37 degrees, as an instance in a scanned building would be. Writes tests_usd.json, exits 1 on a failure."""
import json, math, os, subprocess, sys, tempfile, time, numpy as np
from concurrent.futures import ProcessPoolExecutor

SIZES = [(1219, 2134, "face", "auto"), (2438, 2438, "face", "auto"), (3048, 3048, "face", "auto"), (3658, 4267, "jambs", "auto"), (6096, 4877, "face", "flat67")]
HERE = os.path.dirname(os.path.abspath(__file__)); AT, YAW, DT = (12.0, -3.0, 0.15), 37.0, 1/60
c_, s_ = math.cos(math.radians(YAW)), math.sin(math.radians(YAW)); TURN = np.array([[c_, -s_, 0], [s_, c_, 0], [0, 0, 1]]); D = "/World/site/door"


def ramp(u, L, v):                                                    # smooth way of a hand, 1 s to speed up and to slow down
    v = min(v, math.sqrt(L*v)); T = L/v + 1.0
    return (v*u*u/2, v*u) if u < 1 else (v/2 + v*(u - 1), v) if u < T - 1 else (L - v*(T - u)**2/2, v*(T - u)) if u < T else (L, 0.0)


def cube(name, c, size, kg=None, yaw=0.0, slip=False, gravity=True):
    api = ["PhysicsCollisionAPI", "MaterialBindingAPI"] + (["PhysicsRigidBodyAPI", "PhysicsMassAPI", "PhysxRigidBodyAPI"] if kg else []); f = lambda v: ", ".join(f"{x:.6g}" for x in v)
    more = f"\n            float physics:mass = {kg}\n            bool physxRigidBody:disableGravity = {0 if gravity else 1}\n            float physxRigidBody:sleepThreshold = 0" if kg else ""
    return f'''
        def Cube "{name}" (
            prepend apiSchemas = [{", ".join(f'"{a}"' for a in api)}]
        )
        {{
            double size = 1
            rel material:binding:physics = </World/{"slippery" if slip else "plain"}>{more}
            double3 xformOp:translate = ({f(c)})
            float xformOp:rotateZ = {yaw:.6g}
            float3 xformOp:scale = ({f(size)})
            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateZ", "xformOp:scale"]
        }}'''


def stage(file, W, H, extra=""):
    mat = lambda n, mu, how: f'''
    def Material "{n}" (
        prepend apiSchemas = ["PhysicsMaterialAPI", "PhysxMaterialAPI"]
    )
    {{
        float physics:staticFriction = {mu}
        float physics:dynamicFriction = {mu}
        uniform token physxMaterial:frictionCombineMode = "{how}"
    }}'''
    t = 0.2; T = H + 1.2
    return f'''#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1
    kilogramsPerUnit = 1
    upAxis = "Z"
)

def Xform "World"
{{
    def PhysicsScene "scene"
    {{
        vector3f physics:gravityDirection = (0, 0, -1)
        float physics:gravityMagnitude = 9.81
    }}{mat("plain", 0.6, "average")}{mat("slippery", 0.0, "min")}

    def Xform "site"
    {{
        double3 xformOp:translate = ({AT[0]}, {AT[1]}, {AT[2]})
        float xformOp:rotateZ = {YAW}
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateZ"]

        def "door" (
            prepend references = @{file}@
        )
        {{
        }}
{cube("floor", (0, 0, -0.1), (30, 30, 0.2))}{cube("wall_l", (-W/2 - 0.75, t/2, T/2), (1.5, t, T))}{cube("wall_r", (W/2 + 0.75, t/2, T/2), (1.5, t, T))}{cube("wall_top", (0, t/2, H + 0.6), (W, t, 1.2))}{extra}
    }}
}}
'''


def check(job):
    from px import Px, O
    (w, h, mo, sl), seed, file, mfile, f = job; r = np.random.default_rng(100 + seed); R = []; add = lambda n, v, u, need, ok: R.append((n, float(v), u, need, bool(ok))); W, H, S = w/1000, h/1000, f["S"]; J = D + "/Joints/"
    chain = f["operate"] == "chain"; M = f["inertia"]; fr = f["friction"]; site = lambda p: TURN.T@(np.ravel(p) - AT); world = lambda v: TURN@np.asarray(v, float)
    def Q(s, attr="jointPosition"): return {k.split("/")[-1]: v for k, v in s.joints(attr).items()}
    def links(s): return {k.split("/")[-1]: site(v) for k, v in s.read(O.ARTICULATION_LINK, "position").items()}

    def hand(s, to, speed):                                           # as in the MuJoCo test: one hand at the bar, or at the chain, that gives what friction takes; force through a 0.1 s filter
        x0 = Q(s)["door"]; L = abs(to - x0); sg = np.sign(to - x0); low = top = 0.0
        for i in range(int((L/speed + 1.8)/DT)):
            z, vz = ramp(i*DT, L, speed); F = float(np.clip(sg*fr + 25*M*(x0 + sg*z - Q(s)["door"]) + 8*M*(sg*vz - Q(s, "jointVelocity")["door"]), -4000, 4000))
            if chain: s.push(J + "chain_wheel", F/f["ratio"]*f["wheel_r"]); N = F/f["ratio"]
            else: s.write(O.ARTICULATION_LINK, "force", D + "/bar", (0, 0, F)); N = F
            low += (N - low)*DT/0.1; top = max(top, abs(low)); s.step()
        if chain: s.push(J + "chain_wheel", 0)
        return top

    s = Px(stage(file, W, H), DT); q = Q(s); start = q["door"]; want = {"door", "slack", "edge", "barrel"} | {f"panel_{k}" for k in range(1, len(f["r"]))} | ({"chain_wheel"} if chain else set()); add("joints in the articulation, by name", len(set(q) ^ want), "missing or extra", "0", set(q) == want)
    s.step(300); add("built part open, it starts there and stays for 5 s", 1000*max(abs(Q(s)["door"] - start), abs(start - f["start"])), "mm", "< 1", abs(Q(s)["door"] - start) < 1e-3 and abs(start - f["start"]) < 1e-3)
    lim = 156.0 if chain else 110.0; unit = "at the chain" if chain else "at the handle"; sp = r.uniform(0.15, 0.25)
    F = hand(s, -0.01, sp); s.step(60); add(f"closes by hand, {unit}", F, "N", f"<= {lim:g}", F <= lim and abs(Q(s)["door"]) < 0.005)
    F = hand(s, S + 0.01, sp); s.step(60); add(f"opens by hand, {unit}", F, "N", f"<= {lim:g}", F <= lim and Q(s)["door"] > S - 0.005)
    q = Q(s); off = max(abs(q[k] - math.degrees(f["turns"][k])*q["door"]/S) for k in f["turns"] if k in q); add("open: barrel and chain wheel have turned as far as the curtain winds", off, "degrees off", "< 2", off < 2)
    for sign in (-1, 1):                                              # a shove of 3 m/s2 through the whole travel into both ends; on the way: do all parts keep together?
        s.push(J + "door", sign*(fr + 3*M)); over = part = look = 0.0
        for i in range(150):
            s.step(); q = Q(s); x = q["door"]; over = max(over, x - S, -x); part = max(part, max(abs(q[f"panel_{k}"] - f["r"][k]*x) for k in range(1, len(f["r"]))))
            if i % 3 == 0: L = links(s); look = max(look, max(abs(L[f"slats_{k}"][2] - f["z"][k] - min(x, f["park"][k])) for k in range(1, len(f["z"]))))
        s.push(J + "door", 0); add("shoved at 3 m/s2 into both ends, it stops there", 1000*over, "mm past the end", "< 8", over < 0.008); add("panels keep their ratio to the bar", 1000*part, "mm", "< 2", part < 0.002); add("visible slats keep with the bar, also at 3 m/s2", 1000*look, "mm", "< 15", look < 0.015)
    hand(s, -0.01, 0.3); s.step(30); P0 = links(s); side = 0.0; load = 958*2*f["end"]*f["h"]; N = len(f["r"])
    for sign in (1, -1):
        for _ in range(45): s.write(O.ARTICULATION_LINK, "force", D + "/panel_*", world((0, sign*load/N, 0))); s.write(O.ARTICULATION_LINK, "force", D + "/leaf", world((0, sign*load/N, 0))); s.step(); L = links(s); side = max(side, max(np.abs(L[k] - P0[k])[:2].max() for k in P0 if k.startswith(("leaf", "panel", "bar"))))
    F = hand(s, 0.3*S, sp); add("wind of 958 Pa from both sides, then it still opens", 1000*side, "mm out of the guides", "< 1", side < 1e-3 and F <= lim); s.close()

    for sgn in (-1, 1):                                               # a cart runs into the shut door
        px = r.uniform(-0.5, 0.5)*max(f["w"] - 0.8, 0); y0 = f["yc"] + sgn*0.75; s = Px(stage(mfile, W, H, cube("cart", (px, y0, 0.16), (0.6, 0.7, 0.3), 150, slip=True)), DT); s.write(O.RIGID_BODY, "linearVelocity", "/World/site/cart", world((0, -sgn, 0))); near = 9.0; v = []
        for _ in range(120): s.step(); p = site(s.read(O.RIGID_BODY, "position")["/World/site/cart"]); near = min(near, sgn*(p[1] - f["yc"]) - 0.35); v.append(p[1])
        into = max(0, f["depth"]/2 - near); add("a 150 kg cart hits the shut door at 1 m/s, from both sides", 1000*into, "mm into the curtain", "< 10", into < 0.010 and near < 0.08 and Q(s)["door"] < 0.005); s.close()

    for what, (a, b, hz, kg) in {"pallet": (1.219, 1.016, 0.140, 22), "robot": (0.60, 0.80, 0.350, 60)}.items():       # the motor closes on something
        a = min(a, 0.84*f["w"]); px = r.uniform(-0.5, 0.5)*max(f["w"] - 1.1*a, 0); here = world((px, f["yc"] + r.uniform(-0.25, 0.25)*b, hz/2 + 0.002)) + AT; s = Px(stage(mfile, W, H, cube("thing", (px, 4, hz/2 + 0.001), (a, b, hz), kg, r.uniform(-10, 10))), DT)
        s.write(O.ARTICULATION_JOINT, "jointVelocityTarget", J + "door", 0.2); s.step(int(0.45*S/0.2/DT)); x0 = Q(s)["door"]; s.write(O.RIGID_BODY, "position", "/World/site/thing", here); s.write(O.ARTICULATION_JOINT, "jointVelocityTarget", J + "door", -0.2); n = int(((x0 - hz)/0.2 + 2.5)/DT); hist = []
        for _ in range(n): s.step(); q = Q(s); e = q["edge"]; hist.append(f["edge_k"]*e + f["edge_c"]*max(Q(s, "jointVelocity")["edge"], 0) if e > 1e-4 else 0.0)
        z = links(s)["edge"][2]; hist = np.array(hist); add(f"closing on a {what}, it stops on top", 1000*(z - hz), "mm above it", "-12 to 12", abs(z - hz) < 0.012 and hist.max() > 0 and x0 > hz + 0.2); add(f"closing on a {what}: force in the rubber edge", hist.max(), "N", "<= 400", hist.max() <= 400)
        s.write(O.RIGID_BODY, "position", "/World/site/thing", world((px, 4, hz/2 + 0.001)) + AT); s.step(int((hz/0.2 + 2)/DT)); add(f"{what} taken away, it closes", 1000*Q(s)["door"], "mm from shut", "< 5", Q(s)["door"] < 0.005); s.close()

    size = (f["w"] - 0.01, 0.4, f["h"] - 0.01); s = Px(stage(mfile, W, H, cube("box", (0, 1.4, size[2]/2 + 0.003), size, 50, slip=True, gravity=False)), DT); s.write(O.ARTICULATION_JOINT, "jointVelocityTarget", J + "door", 0.2); s.step(int((S/0.2 + 4)/DT)); x = Q(s)["door"]
    s.write(O.RIGID_BODY, "linearVelocity", "/World/site/box", world((0, -1, 0))); s.step(int(2.8/DT)); v = TURN.T@s.read(O.RIGID_BODY, "linearVelocity")["/World/site/box"].ravel(); p = site(s.read(O.RIGID_BODY, "position")["/World/site/box"]); add("open: a box 10 mm smaller than the clear opening flies through untouched", 1000*np.linalg.norm(v - (0, -1, 0)), "mm/s of change", "< 5", np.linalg.norm(v - (0, -1, 0)) < 0.005 and p[1] < -1.2 and x > S - 0.003)
    t = time.perf_counter(); s.step(600); add("speed on one CPU core", 600/(time.perf_counter() - t), "steps per second", "> 600", True); s.close(); return job[0], R


def main(quick=False):
    import rolling_door as rd
    tmp = tempfile.mkdtemp(prefix="door_"); jobs = []; env = dict(os.environ)
    code = "import sys,json,rolling_door as rd\nfor a in json.loads(sys.argv[1]): d=rd.Door(a[0],a[1],a[2],a[3],operate=a[4],opened=a[5]); d.usd(a[6])"; todo = []
    for z in SIZES:
        d = rd.Door(*z); a, b = (os.path.join(tmp, f"{z[0]}x{z[1]}{e}.usdc") for e in ("", "_motor")); todo += [[*z, "auto", 0.4, a], [*z, "motor", 0.0, b]]
        f = dict(turns=dict(barrel=d.turn, chain_wheel=d.S*d.ratio/d.p["wheel_r"]), S=d.S/1000, r=d.r, start=0.4*d.S/1000, operate=d.operate, inertia=d.inertia, friction=d.fric, ratio=d.ratio, wheel_r=d.p["wheel_r"]/1000, z=[(g[0])/1000 for g in d.groups], park=[p/1000 for p in d.park], end=d.end/1000, w=d.w/1000, h=d.h/1000, yc=d.yc/1000, depth=d.depth/1000, edge_k=d.p["edge_k"], edge_c=d.p["edge_c"])
        jobs += [(z, s, a, b, f) for s in range(1 if quick else 3)]
    subprocess.run([sys.executable, "-c", code, json.dumps(todo)], check=True, cwd=HERE, env=env); seen = {}
    with ProcessPoolExecutor(3) as p:
        for z, R in p.map(check, jobs):
            for n, v, u, need, ok in R: seen.setdefault((n, u, need), []).append((v, ok, z))
    out = []
    for (n, u, need), L in seen.items():
        bad = sorted({z for v, ok, z in L if not ok}); vs = [v for v, _, _ in L]; w = min(vs) if need.startswith(">") else max(vs, key=abs); out.append(dict(test=n, runs=len(L), worst=round(w, 3), unit=u, need=need, ok=not bad)); print("PASS" if not bad else "FAIL", n, "|", len(L), "runs, worst", round(w, 2), u, "| need", need, f"| failed at {bad}" if bad else "", flush=True)
    import ovphysx; json.dump(dict(engine="PhysX, ovphysx " + ovphysx.__version__, steps_per_second=60, seeds=1 if quick else 3, sizes=[list(z) for z in SIZES], results=out), open("tests_usd.json", "w"), indent=1); n = sum(o["ok"] for o in out); print(f"{n}/{len(out)} checks passed, {sum(o['runs'] for o in out)} runs"); return n == len(out)


if __name__ == "__main__": sys.exit(not main("--quick" in sys.argv))
