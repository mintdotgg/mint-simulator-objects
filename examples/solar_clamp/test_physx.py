"""test_physx.py: solar_clamp.usda in PhysX, the engine of Isaac Sim, on the CPU. Not needed for MuJoCo.
   python -m venv ovx; ovx/bin/pip install ovphysx physx-usd-schemas newton-usd-schemas numpy; ovx/bin/python test_physx.py   writes tests_physx.json, exits 1 if a check fails"""
import json, math, os, sys, time, warnings; warnings.filterwarnings("ignore")
import numpy as np
import ovphysx, ovstage
from ovphysx import PhysX
from ovphysx.population import physics_population_descs
from ovphysx.types import ObjectScope, SimObjectType
from ovphysx.samples.python_samples.schema_support import physx_schema_paths
import solar_clamp as sc
P = sc.sizes(); AREA = P["L"]*P["W"]/1e6; COM = sc.weigh(P)["com"]/1e3; G = 37.9*9.81; R = []; T0 = time.time(); PX = None; RB, LINK = SimObjectType.RIGID_BODY, SimObjectType.ARTICULATION_LINK


def check(n, v, ok, u, need): R.append(dict(test=n, value=round(float(v), 4), unit=u, need=need, ok=bool(ok))); print("PASS" if ok else "FAIL", n, "|", round(float(v), 4), u, "| need", need, flush=True)


def engine():
    global PX
    if PX is None:
        PhysX.set_cpu_mode(True); PX = PhysX(); S = [str(p) for p in physx_schema_paths()]
        try: S.append(str(ovphysx.newton_schema_root()))
        except FileNotFoundError: pass
        ovstage.population.register_usd_schemas(S)
    return PX


class Scene:
    def __init__(s, hz=500, **k):
        f = f"_scene{os.getpid()}.usda"; open(f, "w").write(sc.usda(hz=hz, **k)); s.p, s.dt = engine(), 1/hz; s.st = ovstage.Stage("t"); ovstage.population.open_usd_with_desc(s.st, f, ordinal=1, time=ovstage.population.DEFAULT_TIME, descs=physics_population_descs(rendering=False)); s.st.advance_write_floor(ordinal=1).wait(); s.p.wait_task(s.p.attach_ovstage(s.st, read_ordinal=1)); s.p.warmup(); s.p.wait_all(); os.remove(f)
        at = np.array(k.get("module", (0, 0, 0, 0))[:3], float); s.k = int(np.abs(s.read(RB) - at).sum(1).argmin()); s.n = len(s.read(RB))

    def read(s, ty, a="position", w=3):
        with s.p.read_sync(ty, [a], scope=ObjectScope.ALL) as r: return np.concatenate([np.array(g.tensors[0].numpy()).reshape(-1, w) for g in r.groups if g.tensors])*(1000 if a == "position" else 1)

    def rot(s): x, y, z, w = s.read(RB, "orientation", 4)[s.k]; return np.array([[1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)], [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)], [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)]])
    def at(s): return s.read(RB)[s.k]
    def corners(s): o, M = s.at(), s.rot(); return np.array([o + M@np.array([a*P["W"]/2, b*P["L"]/2, 35]) for a in (-1, 1) for b in (-1, 1)])

    def push(s, F=(0, 0, 0), T=(0, 0, 0)):
        c = s.at()/1e3 + s.rot()@COM
        with s.p.write_sync(RB, "wrench") as w:
            for g in w.groups: q = np.zeros(g.tensors[0].shape, np.float32); q[..., s.k, :] = (*F, *T, *c); g.tensors[0].assign(q); w.commit_sync(g)

    def free(s, sec, up=0.0, watch=False):
        lo, hi = np.full((4, 3), 1e9), np.full((4, 3), -1e9)
        for _ in range(int(sec/s.dt)):
            if up: s.push((0, 0, up))
            s.p.step_sync(s.dt)
            if watch: c = s.corners(); lo = np.minimum(lo, c); hi = np.maximum(hi, c)
        return float((hi - lo).max()) if watch else None

    def hand(s, a, old, limit=150.0):
        """The hand of the MuJoCo test. Speeds from the last step."""
        M, o = s.rot(), s.at()/1e3; c = o + M@COM; y = math.radians(a[3]); Rt = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]]); v = (c - old[0])/s.dt if old else np.zeros(3); D = M@old[1].T if old else np.eye(3); w = np.array([D[2, 1] - D[1, 2], D[0, 2] - D[2, 0], D[1, 0] - D[0, 1]])/2/s.dt
        F = 2e4*(np.array(a[:3])/1e3 + Rt@COM - c) - 1300*v; h = math.hypot(F[0], F[1]); F[:2] *= min(1, limit/h) if h else 1; F[2] = np.clip(F[2], -400, 400) + G; E = Rt@M.T; r = np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])/2; s.push(F, np.array([2000, 2000, 600])*r - np.array([200, 120, 170])*w); s.p.step_sync(s.dt); return c, M

    def close(s): s.p.wait_task(s.p.detach_ovstage()); s.st.destroy()


def clamped(hz):
    s = Scene(hz, lift=1.5); s.free(.6); n = s.free(1.0, watch=True); a = s.corners(); o = [n]
    for p in (2400, 4800): s.free(1.0, p*AREA); o.append(float(np.linalg.norm(s.corners() - a, axis=1).max()))
    z = s.at()[2]; s.close(); return (*o, z)


if __name__ == "__main__":
    s = Scene(500, lift=8, target=8, park=90); s.free(.3); a = s.free(1.0, watch=True); z = s.at()[2]; check("500 steps a second, loose on the rails for a second: largest movement of a corner", a, a < .2, "mm peak to peak", "< 0.2"); check("   it lies at the height of the rail", z, abs(z) < .3, "mm", "0 +-0.3")
    b = s.corners(); s.free(.1, 1500*AREA); a = float(np.linalg.norm(s.corners() - b, axis=1).max()); s.close(); check("   uplift 1500 Pa for 0.1 s, clamps open: it moves", a, a > 50, "mm", "> 50")
    n, u, u2, z = clamped(500); check("   clamped, a second at rest: largest movement of a corner", n, n < .2, "mm peak to peak", "< 0.2"); check("   uplift 2400 Pa, 7455 N: it moves", u, u < .5, "mm", "< 0.5"); check("   uplift 4800 Pa, 14910 N: it moves", u2, u2 < .5, "mm", "< 0.5")
    s = Scene(500, lift=8, target=8, park=90, module=(20, 4, 75, .2)); q = None; g = lambda sec: range(int(sec/s.dt))
    for k in g(.43): q = s.hand((20, 4, 75 - 77*min(1, k*s.dt/.385), .2), q)
    for k in g(.68): q = s.hand((20 - 28*min(1, k*s.dt/.28), 4, -2, .2), q)
    s.free(.3); c = s.at(); M = s.rot(); e = [c + M@np.array([-P["W"]/2, y, 35]) for y in (-230, -170, 170, 230)]; o = min(-P["XJ"] + P["GAP"]/2 + P["REACH"] - v[0] for v in e); s.close(); check("   let down 20 mm beside its place, slid home, let go: the mid clamps reach over the frame by", o, o >= 10, "mm", ">= 10"); check("   it lies at the height of the rail", c[2], abs(c[2]) < .3, "mm", "0 +-0.3")
    T = {hz: [round(v, 3) for v in clamped(hz)[:3]] for hz in (120, 240, 1000)}; print("MEASURED other step rates: noise, movement at 2400 and 4800 Pa, mm", T); R.append(dict(measured="other step rates: corner noise at rest, movement at 2400 Pa and at 4800 Pa, mm", value=T))
    n = [r["ok"] for r in R if "ok" in r]; print(f"{sum(n)}/{len(n)} passed in {time.time() - T0:.0f} s", flush=True); json.dump(dict(ovphysx=getattr(ovphysx, "__version__", "?"), results=R), open("tests_physx.json", "w"), indent=1); sys.stdout.flush(); os._exit(not all(n))
