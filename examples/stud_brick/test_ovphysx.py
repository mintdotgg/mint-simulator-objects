"""test_ovphysx.py: the .usda bricks in OvPhysX, a second engine. CPU is enough.
python -m venv ovx; ovx/bin/pip install ovphysx physx-usd-schemas newton-usd-schemas numpy scipy; ovx/bin/python test_ovphysx.py  writes tests_ovphysx.json"""
import json, math, os, sys, time, warnings, numpy as np; warnings.filterwarnings("ignore")
import ovphysx, ovstage, stud_brick as sb
from ovphysx import PhysX
from ovphysx.population import physics_population_descs
from ovphysx.types import ObjectScope, SimObjectType
from ovphysx.samples.python_samples.schema_support import physx_schema_paths
RB = SimObjectType.RIGID_BODY; PHYSX = None; F = f"_scene{os.getpid()}.usda"


def engine():
    global PHYSX
    if PHYSX is None:
        PhysX.set_cpu_mode(True); PHYSX = PhysX(); R = [str(p) for p in physx_schema_paths()]
        try: R.append(str(ovphysx.newton_schema_root()))
        except FileNotFoundError: pass
        ovstage.population.register_usd_schemas(R)
    return PHYSX


class Scene:
    def __init__(s, bricks, hz=240, clamp=False, gravity=9.81, table=True, size=16, more="", others=(), **k):
        """bricks: places of a, b, c ... in mm, or a height, or a dict for usda_brick. clamp: brick a is fixed to the world by a joint of the test bench. others: places (mm) of bodies that stand in the text more."""
        fix = '\n    def PhysicsFixedJoint "clamp"\n    {\n        rel physics:body0 = </World/a>\n        point3f physics:localPos0 = (0, 0, 0)\n        quatf physics:localRot0 = (1, 0, 0, 0)\n        point3f physics:localPos1 = (0, 0, 0)\n        quatf physics:localRot1 = (1, 0, 0, 0)\n    }' if clamp else ""
        B = [b if isinstance(b, dict) else dict(pos=b if isinstance(b, tuple) else (0, 0, b)) for b in bricks]; open(F, "w").write(sb.usda([sb.usda_brick("b" + str(i) if len(B) > 8 else "abcdefgh"[i], size, **dict(k, **b)) for i, b in enumerate(B)], fix + more, table, gravity, hz))
        s.p = engine(); s.dt = 1/hz; s.hz = hz; s.st = ovstage.Stage("t"); ovstage.population.open_usd_with_desc(s.st, F, ordinal=1, time=ovstage.population.DEFAULT_TIME, descs=physics_population_descs(rendering=False)); s.st.advance_write_floor(ordinal=1).wait(); s.p.wait_task(s.p.attach_ovstage(s.st, read_ordinal=1)); s.p.warmup(); s.p.wait_all(); os.remove(F)
        z = s.read("position"); s.o = [int(np.abs(z - w).sum(1).argmin()) for w in np.array([b["pos"] for b in B] + list(others))/1000]     # the engine has its own order

    def read(s, a):
        with s.p.read_sync(RB, [a], scope=ObjectScope.ALL) as r: return np.concatenate([np.array(g.tensors[0].numpy()) for g in r.groups if g.tensors])

    def pos(s): return s.read("position")[s.o]*1000
    def rot(s): return s.read("orientation")[s.o]

    def write(s, a, rows):
        """rows: {body: values}"""
        with s.p.write_sync(RB, a) as w:
            for g in w.groups:
                q = np.zeros(g.tensors[0].shape, np.float32)
                for i, v in rows.items(): q[s.o[i]] = v
                g.tensors[0].assign(q); w.commit_sync(g)

    def step(s, n=1, push=None):
        for _ in range(n):
            if push: s.write("force", push)
            s.p.step_sync(s.dt)

    def close(s): s.p.wait_task(s.p.detach_ovstage()); s.st.destroy()


def pull_off(hz=240, size=16, top=30.0, sec=1.0, **k):
    H = sb.SIZE[size]["H"]; s = Scene([0, H], hz, True, 0.0, False, size, **k); s.step(int(0.1*hz)); n = int(sec*hz); best = None
    for i in range(n):
        s.step(1, {1: (0, 0, top*(i + 1)/n)})
        if s.pos()[1, 2] - s.pos()[0, 2] - H > 1.0: best = top*(i + 1)/n; break
    s.close(); return best


def press_on(hz=240, size=16, top=60.0, sec=1.0, **k):
    H, h = sb.SIZE[size]["H"], sb.SIZE[size]["SH"]; s = Scene([0, H + h + 0.3], hz, True, 0.0, False, size, **k); n = int(sec*hz); c = None
    for i in range(n):
        s.step(1, {1: (0, 0, -top*(i + 1)/n)}); z = s.pos()[1, 2] - s.pos()[0, 2] - H
        if z < 0.05: c = top*(i + 1)/n; break
    s.close(); return c


def gripper(shape, pad, grasp, seed, travel=None, mu=0.45, hz=240, squeeze=20.0, top=1.4):
    """The grasp comparison of grasp.py: same pads, same offsets, 20 N a finger. No gravity and no table: the brick floats, the jaws close, then it is pulled down out of them. Returns the pull at which it has slid 5 mm."""
    (dx, dy, yaw), zt = gr.offsets(seed, grasp); half = 15.9 + 3.5; c = zt + gr.PAD_H/2; J = ""; places = []; mm = lambda *v: "(" + ", ".join(f"{x/1000:.6g}" for x in v) + ")"
    body = lambda n, y, m, col: f'''
    def Xform "{n}" (prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI", "PhysxRigidBodyAPI"])
    {{
        double3 xformOp:translate = {mm(0, y, c)}
        uniform token[] xformOpOrder = ["xformOp:translate"]
        float physics:mass = {m}
        float3 physics:diagonalInertia = (1e-4, 1e-4, 1e-4)
        int physxRigidBody:solverPositionIterationCount = 64
        float physxRigidBody:sleepThreshold = 0{col}
    }}'''
    pc = lambda sg: f'''
        def Cube "pad" (prepend apiSchemas = ["PhysicsCollisionAPI", "PhysxCollisionAPI", "MaterialBindingAPI"])
        {{
            double size = 1
            double3 xformOp:translate = {mm(0, sg*gr.PAD_T/2, 0)}
            float3 xformOp:scale = {mm(gr.PAD_W, gr.PAD_T, gr.PAD_H)}
            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
            float physxCollision:contactOffset = 0.0004
            float physxCollision:restOffset = 0
            rel material:binding:physics = </World/rubber>
        }}'''
    joint = lambda n, a, b, p0, stiff, damp, lim: f'''
    def PhysicsPrismaticJoint "{n}" (prepend apiSchemas = ["PhysicsDriveAPI:linear"])
    {{
        {f"rel physics:body0 = </World/{a}>" if a else ""}
        rel physics:body1 = </World/{b}>
        uniform token physics:axis = "Y"
        point3f physics:localPos0 = {p0}
        quatf physics:localRot0 = (1, 0, 0, 0)
        point3f physics:localPos1 = (0, 0, 0)
        quatf physics:localRot1 = (1, 0, 0, 0)
        {lim}
        uniform token drive:linear:physics:type = "force"
        float drive:linear:physics:stiffness = {stiff}
        float drive:linear:physics:damping = {damp}
        float drive:linear:physics:targetPosition = 0
    }}'''
    lim = lambda a, b: f"float physics:lowerLimit = {a/1000:.6g}\n        float physics:upperLimit = {b/1000:.6g}"
    for sg, n in ((-1, "l"), (1, "r")):
        J += body("jaw_" + n, sg*half, 0.1, pc(sg) if pad == "stiff" else "") + joint("slide_" + n, "", "jaw_" + n, mm(0, sg*half, c), 0, 150, lim(*sorted((0, -sg*half)))); places.append((0, sg*half, c))
    if pad == "sprung":
        for sg, n in ((-1, "l"), (1, "r")): J += body("pad_" + n, sg*(half + 0.01), 0.02, pc(sg)) + joint("spring_" + n, "jaw_" + n, "pad_" + n, "(0, 0, 0)", gr.PAD_K*1000, 4, lim(*sorted((0, sg*(travel or gr.TRAVEL)))))
    J += f'''
    def Material "rubber" (prepend apiSchemas = ["PhysicsMaterialAPI", "PhysxMaterialAPI"])
    {{
        float physics:staticFriction = {mu}
        float physics:dynamicFriction = {mu}
        uniform token physxMaterial:frictionCombineMode = "max"
    }}'''
    s = Scene([dict(pos=(dx, dy, 0), quat=(math.cos(yaw/2), 0, 0, math.sin(yaw/2)), shape=shape)], hz, False, 0.0, False, more=J, others=places); jaws = {1: (0, squeeze, 0), 2: (0, -squeeze, 0)}; s.step(int((0.4 if pad == "sprung" else 0.25)*hz), jaws); z0 = s.pos()[0, 2]
    held = z0 > -4; n = hz; L = 0.0; T = 2*mu*squeeze*top
    if held:
        for i in range(n):
            q = s.pos()[0]
            if z0 - q[2] > 5: break
            L = T*(i + 1)/n; s.write("force", jaws); s.write("wrench", {0: (0, 0, -L, 0, 0, 0, 0, 0, q[2]/1000)}); s.p.step_sync(s.dt)     # in line with the middle of the gripper
    s.close(); return L


if __name__ == "__main__":
    import grasp as gr
    R = []; t0 = time.time(); what = sys.argv[1] if len(sys.argv) > 1 else "all"
    def check(n, v, ok, u, need): R.append(dict(test=n, value=round(float(v), 3), unit=u, need=need, ok=bool(ok))); print("PASS" if ok else "FAIL", n, "|", round(float(v), 3), u, "| need", need, flush=True)
    H = sb.SIZE[16]["H"]; hz = sb.USD0["hz"]; it = sb.USD0["pos_it"]; w = f"{hz} Hz, {it} iterations: "
    if what in ("all", "brick"):
        s = Scene([0, H]); s.step(hz); e = np.abs(s.pos()[:, 2] - [0, H]).max(); q = s.rot(); tilt = np.degrees(2*np.hypot(q[:, 0], q[:, 1])).max(); s.close(); check(w + "two bricks at rest for a second: height is off by", e, e < 0.05 and tilt < 0.1, "mm", "< 0.05, tilt < 0.1 deg")
        f = pull_off(); check(w + "pull-off force, asked 10 N", f or 99, f and 6 < f < 18, "N", "6 to 18, the range on real bricks"); p = press_on(); check(w + "press-on force", p or 99, p and p < 30, "N", "< 30")
        s = Scene([0, H], hz, True, 0.0, False); s.step(hz//4, {1: (0, 0, 5.0)}); a = s.pos()[1, 2]; s.step(hz, {1: (0, 0, 5.0)}); a = s.pos()[1, 2] - a; s.close(); check(w + "holds half the asked force: creeps in a second", a, a < 0.5, "mm", "< 0.5")
        s = Scene([0, H], hz, True, 0.0, False); s.step(hz//2, {1: (0, 8.0, 0)}); a = np.abs(s.pos()[1] - [0, 0, H]).max(); s.close(); check(w + "pushed across with 8 N at half height: it has moved", a, a < 0.5, "mm", "< 0.5")
        s = Scene([0, H, 2*H, 3*H]); s.step(2*hz); a = np.abs(s.pos()[3] - [0, 0, 3*H]).max(); s.close(); check(w + "a tower of four after 2 s: its top has moved", a, a < 0.5, "mm", "< 0.5")
        low = []; r = np.random.default_rng(3); corner = np.array([[x*31.8, y*15.9, z] for x in (-1, 1) for y in (-1, 1) for z in (0, 23.8)])
        for k in range(6):
            q = r.normal(size=4); q /= np.linalg.norm(q); s = Scene(([dict(pos=(0, 0, 0))] if k % 2 else []) + [dict(pos=(r.uniform(-5, 5), 0, 45 + 24*(k % 2)), quat=tuple(q), extra="\n        vector3f physics:velocity = (0, 0, -1)")]); s.step(int(1.2*hz)); x, y, z, c = s.rot()[-1]; M = np.array([[1 - 2*(y*y + z*z), 2*(x*y - z*c), 2*(x*z + y*c)], [2*(x*y + z*c), 1 - 2*(x*x + z*z), 2*(y*z - x*c)], [2*(x*z - y*c), 2*(y*z + x*c), 1 - 2*(x*x + y*y)]]); low.append((corner@M.T)[:, 2].min() + s.pos()[-1, 2]); s.close()
        check(w + "dropped at 1 m/s, six turns, half of them on a brick: lowest corner at the end", min(low), min(low) > -1, "mm", "> -1: nothing went through")
        T = []
        for h, i in ((120, 16), (120, 64), (240, 16), (240, 64), (500, 32)): sb.USD0.update(hz=h, pos_it=i); T.append(dict(hz=h, position_iterations=i, pull_off_N=pull_off(h), press_on_N=press_on(h)))
        sb.USD0.update(hz=hz, pos_it=it); print("MEASURED clutch, 10 N asked:", json.dumps(T)); R.append(dict(measured="clutch by step rate and position iterations, 10 N asked", value=T))
        V = []
        for n in (1, 50): s = Scene([(((i % 3) - 1)*74, ((i//3) % 4 - 1.5)*42, 3 + 32*(i//12)) for i in range(n)] if n > 1 else [0]); s.step(hz//2); t = time.time(); s.step(hz//2); V.append(dict(bricks=n, steps_per_s=round((hz//2)/(time.time() - t)))); s.close()
        print("MEASURED speed on the CPU:", json.dumps(V)); R.append(dict(measured="steps a second on the CPU", value=V))
    if what in ("all", "grasp"):
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 6; G = {(s_, p_, g_): [gripper(s_, p_, g_, k) for k in range(n)] for s_ in ("box", "true") for p_ in ("stiff", "sprung") for g_ in ("sides", "studs")}; G["true", "sprung 12.5 mm", "studs"] = [gripper("true", "sprung", "studs", k, 12.5) for k in range(n)]
        for k, v in G.items(): print("MEASURED pull, N:", *k, round(float(np.median(v)), 1), f"({min(v):.1f} to {max(v):.1f})", flush=True)
        R.append(dict(measured=f"pull in OvPhysX, N, friction 0.45, {n} seeds", value={" ".join(k): [round(x, 2) for x in v] for k, v in G.items()})); m = lambda *k: float(np.median(G[k]))
        check(w + "one box, soft pads: pull of the stud pinch over the side grasp", m("box", "sprung", "studs")/m("box", "sprung", "sides"), abs(m("box", "sprung", "studs")/m("box", "sprung", "sides") - 1) < 0.1, "", "1.0"); check(w + "true shape, soft pads: the same", m("true", "sprung", "studs")/m("true", "sprung", "sides"), m("true", "sprung", "studs")/m("true", "sprung", "sides") < 0.4, "", "< 0.4"); check(w + "true shape, stiff pads: the same", m("true", "stiff", "studs")/m("true", "stiff", "sides"), m("true", "stiff", "studs")/m("true", "stiff", "sides") > 0.6, "", "> 0.6: the studs alone do not make the pinch weak"); check(w + "true shape, pads that give 12.5 mm instead of 12.9: pull of the stud pinch over the side grasp", m("true", "sprung 12.5 mm", "studs")/m("true", "sprung", "sides"), m("true", "sprung 12.5 mm", "studs")/m("true", "sprung", "sides") > 0.6, "", "> 0.6: the same switch")
    print(f"{sum(r.get('ok', True) for r in R if 'test' in r)}/{sum('test' in r for r in R)} passed in {time.time() - t0:.0f} s"); json.dump(dict(ovphysx=getattr(ovphysx, "__version__", "0.8.1"), results=R), open(f"tests_ovphysx{'' if what == 'all' else '_' + what}.json", "w"), indent=1); sys.stdout.flush(); os._exit(not all(r.get("ok", True) for r in R))
