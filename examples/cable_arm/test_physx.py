"""test_physx.py: the USD file in PhysX, the engine of Isaac Sim and Isaac Lab, on the CPU. Not needed for MuJoCo. CC0 1.0 (public domain).

    python -m venv ovx; ovx/bin/pip install ovphysx physx-usd-schemas newton-usd-schemas numpy scipy mujoco usd-core; ovx/bin/python test_physx.py [steps per second]

The same questions as in MuJoCo, asked of cable_arm.usda and judged by the same success.py: does the start pose lie still, does the fitted arm stay fitted, does the outer clip snap on, does it hold 100 N, does the arm follow the server?
Writes tests_physx.json, exits 1 if a check fails."""
import json, math, os, subprocess, sys, time, warnings; warnings.filterwarnings("ignore")
import numpy as np

HZ = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 1000; T0 = time.time(); R = []
if len(sys.argv) > 1 and sys.argv[1] == "write":                                                    # the USD library and the PhysX package do not share a process
    import cable_arm as ca
    ca.usd("_start.usda"); ca.usd("_fitted.usda", start={}); ca.usd("_open.usda", start=dict(open_deg=math.degrees(22/423))); ca.usd("_free.usda", start={}, latches=False); sys.exit()
subprocess.run([sys.executable, __file__, "write"], check=True)
import ovphysx, ovstage, cable_arm as ca, success as su
from ovphysx import PhysX
from ovphysx.population import physics_population_descs
from ovphysx.types import TensorType as TT
from ovphysx.samples.python_samples.schema_support import physx_schema_paths
PhysX.set_cpu_mode(True); PX = PhysX(); P_ = [str(p) for p in physx_schema_paths()]
try: P_.append(str(ovphysx.newton_schema_root()))
except FileNotFoundError: pass
ovstage.population.register_usd_schemas(P_)


def check(n, v, ok, u, need): R.append(dict(test=n, value=round(float(v), 3), unit=u, need=need, ok=bool(ok))); print("PASS" if ok else "FAIL", n, "|", round(float(v), 3), u, "| need", need, flush=True)


class Scene:
    """The file in PhysX, read and pushed through the same link tensors as in Isaac Lab."""
    def __init__(s, path, keep=False):
        s.st = ovstage.Stage("t"); ovstage.population.open_usd_with_desc(s.st, path, ordinal=1, time=ovstage.population.DEFAULT_TIME, descs=physics_population_descs(rendering=False)); s.st.advance_write_floor(ordinal=1).wait(); PX.wait_task(PX.attach_ovstage(s.st, read_ordinal=1)); PX.warmup(); PX.wait_all(); keep or os.remove(path); s.b, s.at, s.dt = {}, {}, 1/HZ
        for a in ("fixture", "arm"):
            q = PX.create_tensor_binding(pattern="/cable_arm/" + a, tensor_type=TT.ARTICULATION_LINK_POSE); w = PX.create_tensor_binding(pattern="/cable_arm/" + a, tensor_type=TT.ARTICULATION_LINK_WRENCH); s.b[a] = (q, w, np.zeros(q.shape, np.float32), np.zeros(w.shape, np.float32)); s.at.update({n.split("/")[-1]: (a, i) for i, n in enumerate(q.body_names)})
        s.read()

    def read(s):
        for q, _, p, _ in s.b.values(): q.read(p)

    def S(s):
        out = {}
        for n, (a, i) in s.at.items(): x, y, z, w = s.b[a][2][0, i, 3:7].astype(float); out[n] = (s.b[a][2][0, i, :3].astype(float), np.array([[1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)], [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)], [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)]]))
        return out

    def force(s, body, F, xyz):
        """F in N at a point of a part that is given where it sits when everything is fitted, mm."""
        a, i = s.at[body]; p, Q = s.S()[body]; s.b[a][3][0, i] = [*F, 0, 0, 0, *(p + Q@((np.array(xyz, float) - su.ORIGIN[body])/1e3))]

    def step(s):
        for _, w, _, f in s.b.values(): w.write(f)
        PX.step_sync(s.dt); s.read()
        for _, _, _, f in s.b.values(): f[:] = 0

    def close(s): [b.destroy() for q in s.b.values() for b in q[:2]]; PX.wait_task(PX.detach_ovstage()); s.st.destroy()


s = Scene("_start.usda"); S0 = s.S()                                                                 # the file as delivered: bar swung out, arm on the bench
for _ in range(HZ): s.step()
S = s.S(); move = {n: float(np.linalg.norm(S[n][0] - S0[n][0]))*1e3 for n in S}; far = max(move, key=move.get); check(f"start pose left alone for 1 s: the part that moves most ({far})", move[far], move[far] < 1.0 and su.score(S) == 0, "mm", "< 1, score 0"); s.close()

s = Scene("_fitted.usda"); print("links", len(s.at), "at", HZ, "steps a second")
for _ in range(HZ): s.step()
S = s.S(); check("fitted arm left alone for 1 s: score", su.score(S), su.score(S) == 1, "", "1"); print("   ", {n: v["value"] for n, v in su.steps(S).items()}, su.why(S)); s.close()

s = Scene("_open.usda"); body, at = "outer_basket", (*ca.OUTER_PIVOT, 80); x0 = s.S()[body]; pt = lambda: (lambda p, Q: (p + Q@((np.array(at) - su.ORIGIN[body])/1e3))*1e3)(*s.S()[body]); w0 = x = pt()[0]; F = top = 0.0; n = int(23.5/20*HZ); C = []
for i in range(n + int(0.3*HZ)):                                                                     # led at 20 mm/s, as in MuJoCo, force read through a 10 ms filter
    q = pt()[0]; v = (q - x)/1e3/s.dt; x = q; f = float(np.clip(30*(w0 + min(i*s.dt*20, 23.5) - q) - 80*(v - (0.02 if i < n else 0)), -160, 160)); F += min(1, s.dt/0.01)*(f - F); d = su.clip_state(s.S(), "outer")[0]["front_mm"]; C.append((d, F))
    if 0.6 < d < 20: top = max(top, F)
    s.force(body, (f, 0, 0), at); s.step()
v, bad = su.clip_state(s.S(), "outer"); print("   ", {k: round(float(q), 2) for k, q in v.items()}, bad or "latched"); check("outer clip: push until it snaps on", top, 15 <= top <= 32, "N", "15 to 32 (MuJoCo 21.6)"); check("outer clip: catch behind the tooth", v["catch_mm"], not bad, "mm", ">= 1.5, latched")
for i in range(int(0.5*HZ)): s.force(body, (-100*min(1, 6*i/HZ), 0, 0), at); s.step()
v, bad = su.clip_state(s.S(), "outer"); check("outer clip: pulled with 100 N, it gives", v["front_mm"], v["front_mm"] < 0.8 and not bad, "mm", "< 0.8"); s.close()

A, good, worst, why = 300.0, 0, 0.0, []                                                               # the slide at three speeds: one lucky run is not a result
for T in (3.0, 2.4, 3.8):
    s = Scene("_free.usda", keep=T != 3.8); far = 0.0; lost = None
    for _ in range(HZ//2): s.step()                                                                  # the hinge end drops its 3 mm onto the bar first
    x = home = s.S()["server"][0][0]*1e3; F = top = 0.0
    for i in range(int((2*T + 0.8)*HZ)):
        t = i*s.dt; u = min(t, T) if t < T + 0.3 else min(t - 0.3, 2*T); w = A*(1 - math.cos(math.pi*u/T)); vw = A*math.pi/T*math.sin(math.pi*u/T)*(u < 2*T); q = s.S()["server"][0][0]*1e3; v = (q - x)/s.dt; x = q; f = float(np.clip(6*(w - (q - home)) - 0.25*(v - vw), -60, 60)); F += min(1, s.dt/0.02)*(f - F); top = max(top, F) if t < T else top
        s.force("server", (f, 0, 0), (480, 0, 79.5)); s.step(); far = max(far, q - home)
        if i % (HZ//10) == 0 and lost is None and (su.clip_state(s.S(), "inner")[1] or su.clip_state(s.S(), "outer")[1]): lost = q - home
    S = s.S(); ok = far > 595 and lost is None and su.score(S) == 1; good += ok; worst = max(worst, top); why.append(f"{T:g} s out: {far:.0f} mm, largest pull {top:.1f} N, score {su.score(S):.2f}" + (f", a clip off at {lost:.0f} mm" if lost is not None else "") + ("" if ok else ", " + su.why(S))); print("   ", why[-1], flush=True); s.close()
check("server out 600 mm and back at three speeds: arm follows, clips stay on, score 1", good, good == 3, "of 3", "3"); check("largest pull on the way out", worst, worst < 30, "N", "< 30 (MuJoCo 15.3)")
n = sum(r["ok"] for r in R); print(f"{n} of {len(R)} passed in {time.time() - T0:.0f} s", flush=True); json.dump(dict(license="CC0 1.0", ovphysx=getattr(ovphysx, "__version__", "?"), steps_per_second=HZ, results=R), open("tests_physx.json", "w"), indent=1); sys.stdout.flush(); os._exit(n < len(R))
