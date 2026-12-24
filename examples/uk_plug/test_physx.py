"""test_physx.py: the USD file in PhysX, the engine of Isaac Sim, on the CPU. Not needed for MuJoCo.
    python -m venv ovx; ovx/bin/pip install ovphysx physx-usd-schemas newton-usd-schemas numpy; ovx/bin/python test_physx.py        writes tests_physx.json, exits 1 if a check fails
The plug slides on a straight guide and is led by the same position control as in hand.py (20,000 N/m, 240 N s/m, at most 80 N); hand and plug weigh 0.775 kg together."""
import json, os, sys, time, warnings; warnings.filterwarnings("ignore")
import numpy as np
import ovphysx, ovstage
from ovphysx import PhysX
from ovphysx.population import physics_population_descs
from ovphysx.types import ObjectScope, SimObjectType
from ovphysx.samples.python_samples.schema_support import physx_schema_paths
import uk_plug as U
R = []; T0 = time.time(); PX = None; RB, LINK = SimObjectType.RIGID_BODY, SimObjectType.ARTICULATION_LINK
GUIDE = '''
def PhysicsPrismaticJoint "guide"
{
    rel physics:body1 = </uk_plug/plug>
    uniform token physics:axis = "X"
    point3f physics:localPos0 = (0, 0, 0)
    quatf physics:localRot0 = (1, 0, 0, 0)
    point3f physics:localPos1 = (0, 0, 0)
    quatf physics:localRot1 = (1, 0, 0, 0)
    float physics:lowerLimit = -0.1
    float physics:upperLimit = 0.05
}
'''


def check(n, v, ok, u, need): R.append(dict(test=n, value=round(float(v), 3), unit=u, need=need, ok=bool(ok))); print("PASS" if ok else "FAIL", n, "|", round(float(v), 2), u, "| need", need, flush=True)
def note(n, v, u): R.append(dict(measured=n, value=v, unit=u)); print("MEASURED", n, "|", v, u, flush=True)


def engine():
    global PX
    if PX is None:
        PhysX.set_cpu_mode(True); PX = PhysX(); S = [str(p) for p in physx_schema_paths()]
        try: S.append(str(ovphysx.newton_schema_root()))
        except FileNotFoundError: pass
        ovstage.population.register_usd_schemas(S)
    return PX


class Scene:
    def __init__(s, x=-26.0, hz=500, guide=True, **k):
        f = f"_scene{os.getpid()}.usda"; open(f, "w").write(U.usda(x, looks=bool(k.get("lying")), hz=hz, extra=GUIDE if guide else "", **k)); at0 = U.LYING[0] if k.get("lying") else (x, 0, 0); s.p, s.dt, s.cmd, s.f, s.push = engine(), 1/hz, x, 0.0, 80.0
        s.st = ovstage.Stage("t"); ovstage.population.open_usd_with_desc(s.st, f, ordinal=1, time=ovstage.population.DEFAULT_TIME, descs=physics_population_descs(rendering=False)); s.st.advance_write_floor(ordinal=1).wait(); s.p.wait_task(s.p.attach_ovstage(s.st, read_ordinal=1)); s.p.warmup(); s.p.wait_all(); os.remove(f)
        B = U.socket_bodies(looks=False)[1:]; L = s.read(LINK); at = {b.name: np.array(b.at, float) + (U.opened(b)*np.array(b.joint["axis"]) if x > -1 else 0) for b in B}; s.at0 = {b.name: np.array(b.at, float) for b in B}; s.i = {n: int(np.abs(L - a).sum(1).argmin()) for n, a in at.items() if n != "shutter"}
        s.i["shutter"] = next(i for i in range(len(L)) if i not in s.i.values() and abs(L[i]).sum() < 7 and (i > 0 or len(L) == 7)); s.k = int(np.abs(s.read(RB) - at0).sum(1).argmin()); s.x = x

    def read(s, ty, a="position"):
        with s.p.read_sync(ty, [a], scope=ObjectScope.ALL) as r: return np.concatenate([np.array(g.tensors[0].numpy()).reshape(-1, 4 if a == "orientation" else 3) for g in r.groups if g.tensors])*(1 if a == "orientation" else 1000)

    def force(s, F):
        with s.p.write_sync(RB, "force") as w:
            for g in w.groups: q = np.zeros(g.tensors[0].shape, np.float32); q[..., s.k, :] = F; g.tensors[0].assign(q); w.commit_sync(g)

    def plug(s): return s.read(RB)[s.k]
    def rot(s): x, y, z, w = s.read(RB, "orientation")[s.k]; return np.array([[1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)], [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)], [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)]])
    def left(s): return U.left_mm(s.plug(), s.rot())
    def shutter(s): return -s.read(LINK)[s.i["shutter"]][2]

    def go(s, to, speed=40.0, rest=0.1):
        a, T = s.cmd, abs(to - s.cmd)/speed; log = []; c = s.dt/(0.005 + s.dt)
        for i in range(int(round((T + rest)/s.dt))):
            s.cmd = a + (to - a)*min(1.0, (i + 1)*s.dt/T); x = s.plug()[0]; F = float(np.clip(20.0*(s.cmd - x) - 0.240*(x - s.x)/s.dt, -s.push, s.push)); s.x = x; s.force((F, 0, 0)); s.p.step_sync(s.dt); s.f += c*(F - s.f); log.append((-x, s.f, s.shutter()))
        return log

    def pull(s, F, sec):
        for _ in range(int(sec/s.dt)): s.force((-F, 0, 0)); s.p.step_sync(s.dt)

    def close(s): s.p.wait_task(s.p.detach_ovstage()); s.st.destroy()


def in_and_out(hz):
    s = Scene(hz=hz, plug_kg=0.775); a = s.go(3.0); l, o = s.left(), s.shutter(); b = s.go(-26.0); q = s.shutter(); s.close(); n = next((i for i, v in enumerate(a) if v[0] < 0.05), len(a)); return l, o, q, max(v[1] for v in a[:n]), -min(v[1] for v in b), a, b


def main():
    J = json.load(open("tests.json"))["results"]; val = lambda n: next(r["value"] for r in J if r.get("test") == n); P0, W0 = val("largest push on the way in"), val("pull that takes it out")
    l, o, q, P, W, a, b = in_and_out(500)
    check("500 steps a second, pushed in: it goes fully in", l, l < 0.1, "mm left", "< 0.1"); check("   the shutters are open", o, o > 4.9, "mm", f"> 4.9 of {U.OPEN}"); check("   largest push on the way in, against MuJoCo", P/P0, 0.75 < P/P0 < 1.25, f"({P:.1f} N to {P0:.1f} N)", "0.75 to 1.25")
    check("   pull that takes it out, against MuJoCo", W/W0, 0.8 < W/W0 < 1.2, f"({W:.1f} N to {W0:.1f} N)", "0.8 to 1.2"); check("   pull that takes it out", W, W <= 36, "N", "<= 36"); check("   out again: the shutters are shut", q, abs(q) < 0.1, "mm open", "< 0.1")
    s = Scene(hz=500, plug_kg=0.775, with_pins=("line", "neutral")); s.push = 2*P0; s.go(8.0, rest=0.3); x, q = s.plug()[0] + U.MID["O"], s.shutter(); s.close(); check(f"line and neutral pins without the earth pin, {2*P0:.0f} N: the shutters have moved", q, abs(q) < U.LAP, "mm", f"< {U.LAP}: the holes stay covered"); check("   and the pins stand", x, x < 5.6, "mm deep", "< 5.6, at the shutters")
    s = Scene(0.0, 500, False); s.pull(0, 0.5); s.pull(10, 0.5); l = s.left(); s.close(); check("plugged in, no guide, left alone and then pulled at 10 N: it stays in", l, l < 0.2, "mm left", "< 0.2")
    s = Scene(guide=False, lying=True); a = s.plug(); s.pull(0, 1.0); l = float(np.linalg.norm(s.plug() - a)); s.close(); check("the file as it is: the plug lies on the table, after a second it has moved", l, l < 0.5, "mm", "< 0.5")
    V = {}
    for hz in (120, 240, 1000): l, o, q, P, W, *_ = in_and_out(hz); V[hz] = [round(v, 2) for v in (l, P, W)]
    note("other step rates: mm left, push N, pull N", V, ""); n = [r["ok"] for r in R if "ok" in r]; print(f"{sum(n)}/{len(n)} passed in {time.time() - T0:.0f} s", flush=True)
    json.dump(dict(ovphysx=getattr(ovphysx, "__version__", "?"), results=R), open("tests_physx.json", "w"), indent=1); sys.stdout.flush(); os._exit(not all(n))


if __name__ == "__main__": main()
