"""python test_job.py mujoco|drake <out>: the camshaft loading job, measured. Writes tests_job_<simulator>.json, exits 1 if anything fails."""
import json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sizes import AX_F, AX_T, CYL, MID, PITCH
SIM, OUT = sys.argv[1:3]; R = []; G = 9.81
SLOTS = [(i - 3.5)*PITCH for i in range(8)]; FT = json.load(open(f"{OUT}/camshaft_i4/asset.json"))


def check(name, value, ok, unit="", need=""):
    R.append(dict(test=name, value=round(float(value), 4), unit=unit, need=need, ok=bool(ok))); print("PASS" if ok else "FAIL", name, "|", round(float(value), 4), unit, "| need", need, flush=True)


def hand(t, m, p, c0, ax, want, v, w, z, soft=2000):
    """A hand that lowers or lifts the shaft by its middle: z is the height it wants, sideways it is soft (2 N/mm), it keeps the shaft level and pointing at `want`. Returns force and torque at the centre of mass."""
    f = np.array([*(soft*(c0[:2] - p[:2]) - 60*v[:2]), np.clip(m*G + 3000*(z - p[2]) - 100*v[2], 0, 80)]); along = ax*np.dot(ax, w)
    return f, 40*np.cross(ax, want) - 1.0*(w - along) - 0.01*along


def note(name, value, unit=""): R.append(dict(measured=name, value=value, unit=unit)); print("MEASURED", name, "|", value, unit, flush=True)


if SIM == "mujoco":
    import mujoco as mj

    def scene(shafts, tray=False, fixture=False):
        sp = mj.MjSpec(); sp.option.timestep = 0.001; sp.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST; sp.option.cone = mj.mjtCone.mjCONE_ELLIPTIC; sp.option.impratio = 10
        sp.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_PLANE, size=[3, 3, .1], friction=[0.8, .005, .0001], solref=[0.004, 1]); fresh = lambda n: mj.MjSpec.from_file(f"{OUT}/{n}/{n}.xml")

        def put(n, pre, pos): c = fresh(n); c.option.timestep = sp.option.timestep; sp.worldbody.add_frame(pos=pos).attach_body(c.worldbody.first_body(), pre, "")
        if tray: put("camshaft_tray_8", "t_", [0, 0, 0])
        if fixture: put("camshaft_fixture", "f_", [0, 0, 0])
        for i, p in enumerate(shafts): put("camshaft_i4", f"s{i}_", p)
        m = sp.compile(); d = mj.MjData(m); mj.mj_forward(m, d); return m, d
    ends = lambda m, d, i: [d.xpos[m.body(f"s{i}_camshaft").id] + d.xmat[m.body(f"s{i}_camshaft").id].reshape(3, 3)@np.array([x, 0, 0]) for x in (CYL[0], CYL[3])]
    worst = [0.0]

    def run(m, d, t, each=None):
        for _ in range(int(round(t/m.opt.timestep))):
            d.xfrc_applied[:] = 0
            if each: each()
            mj.mj_step(m, d)
            if d.ncon: worst[0] = max(worst[0], float(-d.contact.dist[:d.ncon].min()))
        assert np.isfinite(d.qpos).all(), "simulation blew up"
    m, d = scene([[-MID, y, AX_T + 0.0008] for y in SLOTS], tray=True); check("shaft weighs what asset.json says", m.body("s0_camshaft").mass[0], abs(m.body("s0_camshaft").mass[0] - FT["mass"]) < 1e-3, "kg", str(FT["mass"]))
    run(m, d, 2.0); q0 = d.qpos.copy(); z = [abs(e[2] - AX_T) for i in range(8) for e in ends(m, d, i)]; check("all eight shafts lie in their slots", max(z)*1000, max(z) < 5e-4, "mm off in height, the worst of 16 journals", "< 0.5")
    run(m, d, 3.0); dq = np.abs(d.qpos - q0).max(); check("nothing moves for 3 s", dq*1000, dq < 3e-4, "mm or mrad", "< 0.3")
    b = m.body("s3_camshaft").id; others = [m.body(f"s{i}_camshaft").id for i in range(8) if i != 3]; p0 = d.xpos[others].copy(); com = d.xipos[b].copy(); peak = [0.0]; t0 = d.time; I = m.body_inertia[b].max()
    def lift():                                                  # straight up at 100 mm/s, free sideways
        f, tq = hand(0, m.body_mass[b], d.xipos[b], com, d.xmat[b].reshape(3, 3)[:, 0], [1, 0, 0], d.cvel[b][3:], d.cvel[b][:3], com[2] + 0.10*(d.time - t0), soft=0)
        d.xfrc_applied[b, :3], d.xfrc_applied[b, 3:] = f, tq; peak[0] = max(peak[0], f[2])
    run(m, d, 1.0, lift); up = d.xipos[b][2] - com[2]; mv = np.abs(d.xpos[others] - p0).max(); wgt = m.body_mass[b]*G
    check("one shaft lifts out", up*1000, up > 0.09, "mm in 1 s", "> 90"); check("it comes out without catching", peak[0]/wgt, peak[0] < 1.35*wgt, "times its weight, the largest pull", "< 1.35"); check("its neighbours stay", mv*1000, mv < 2e-4, "mm", "< 0.2")

    def drop(dy=0.0, dx=0.0, yaw=0.0):
        m, d = scene([[-MID + dx, dy, AX_F + 0.024]], fixture=True); a = m.joint("s0_camshaft_i4_free").qposadr[0]; d.qpos[a+3:a+7] = [math.cos(yaw/2), 0, 0, math.sin(yaw/2)]; bb = m.body("s0_camshaft").id; mj.mj_forward(m, d); t0 = d.time; h = d.xipos[bb][2]
        c0 = d.xipos[bb].copy(); want = [math.cos(yaw), math.sin(yaw), 0]
        def lower():                                             # down at 20 mm/s, lets go after 1.6 s
            if d.time - t0 < 1.6: d.xfrc_applied[bb, :3], d.xfrc_applied[bb, 3:] = hand(0, m.body_mass[bb], d.xipos[bb], c0, d.xmat[bb].reshape(3, 3)[:, 0], want, d.cvel[bb][3:], d.cvel[bb][:3], h - 0.020*(d.time - t0))
        run(m, d, 3.0, lower); e = ends(m, d, 0); return m, d, max(abs(x[2] - AX_F) for x in e), e
    m, d, off, e = drop(); check("set down straight, it is seated", off*1000, off < 3e-4, "mm off in height, the worse end", "< 0.3")
    b = m.body("s0_camshaft").id
    for name, f, lim in (("20 N along the shaft move it", [20, 0, 0], 2.2), ("10 N across move it", [0, 10, 0], 1.1)):
        def push(): d.xfrc_applied[b, :3] = f
        x0 = d.xpos[b].copy(); run(m, d, 0.8, push); s = np.linalg.norm(d.xpos[b] - x0); check(name, s*1000, s*1000 < lim, "mm", f"< {lim}, the play of the fixture"); run(m, d, 0.4)
    steps = [0, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5]; side = {s: bool(drop(dy=s/1000)[2] < 3e-4) for s in steps}; along = {s: bool(drop(dx=s/1000)[2] < 3e-4) for s in steps}; turn = {s: bool(drop(yaw=math.radians(s))[2] < 3e-4) for s in (0, 0.25, 0.5, 0.75, 1, 1.5, 2)}
    last = lambda r: max([k for k, v in r.items() if v and all(r[j] for j in r if j <= k)] or [-1])
    note("largest error along the shaft that still seats", last(along), "mm"); note("largest turn that still seats", last(turn), "degrees")
    note("seated or wedged, by error across", {str(k): "seated" if v else "wedged" for k, v in side.items()}); note("seated or wedged, by error along", {str(k): "seated" if v else "wedged" for k, v in along.items()}); note("seated or wedged, by turn in degrees", {str(k): "seated" if v else "wedged" for k, v in turn.items()})
    check("5 mm too far along, it wedges", 5, not along[5], "mm of error", "not seated"); check("deepest overlap of two shapes", worst[0]*1000, worst[0] < 4e-4, "mm, in all runs", "< 0.4")
else:
    import logging
    from pydrake.all import AddMultibodyPlantSceneGraph, ContactModel, CoulombFriction, DiagramBuilder, DiscreteContactApproximation, ExternallyAppliedSpatialForce, HalfSpace, Parser, RigidTransform, RollPitchYaw, Simulator, SpatialForce
    logging.getLogger("drake").setLevel(logging.ERROR)

    def scene(shafts, tray=False, fixture=False, yaw=0.0):
        b = DiagramBuilder(); plant, sg = AddMultibodyPlantSceneGraph(b, 1e-3); plant.set_contact_model(ContactModel.kHydroelasticWithFallback); plant.set_discrete_contact_approximation(DiscreteContactApproximation.kLagged)
        plant.RegisterCollisionGeometry(plant.world_body(), RigidTransform(), HalfSpace(), "ground", CoulombFriction(0.8, 0.7)); ps = Parser(plant); ps.SetAutoRenaming(True); add = lambda n: ps.AddModels(f"{OUT}/{n}/{n}_drake.urdf")[0]
        if tray: k = add("camshaft_tray_8"); plant.WeldFrames(plant.world_frame(), plant.GetFrameByName("tray", k))
        if fixture: k = add("camshaft_fixture"); plant.WeldFrames(plant.world_frame(), plant.GetFrameByName("fixture", k))
        ms = [add("camshaft_i4") for _ in shafts]; plant.Finalize(); dg = b.Build(); c = dg.CreateDefaultContext(); pc = plant.GetMyMutableContextFromRoot(c); bs = [plant.GetBodyByName("camshaft", k) for k in ms]
        for q, p in zip(bs, shafts): plant.SetFreeBodyPose(pc, q, RigidTransform(RollPitchYaw(0, 0, yaw), p))
        s = Simulator(dg, c); plant.get_applied_spatial_force_input_port().FixValue(pc, []); s.Initialize(); return plant, pc, s, bs
    ends = lambda x: [x.multiply(np.array([v, 0, 0])) for v in (CYL[0], CYL[3])]
    plant, pc, s, bs = scene([[-MID, y, AX_T + 0.0008] for y in SLOTS], tray=True); s.AdvanceTo(2.0); X = [plant.EvalBodyPoseInWorld(pc, q) for q in bs]; M = bs[0].default_mass(); check("shaft weighs what asset.json says", M, abs(M - FT["mass"]) < 1e-3, "kg", str(FT["mass"]))
    z = [abs(e[2] - AX_T) for x in X for e in ends(x)]; check("all eight shafts lie in their slots", max(z)*1000, max(z) < 5e-4, "mm off in height, the worst of 16 journals", "< 0.5")
    s.AdvanceTo(5.0); Y = [plant.EvalBodyPoseInWorld(pc, q) for q in bs]; mv = max(np.linalg.norm(a.translation() - b.translation()) for a, b in zip(X, Y)); check("nothing moves for 3 s", mv*1000, mv < 3e-4, "mm", "< 0.3")

    def drop(dy=0.0, dx=0.0, yaw=0.0):
        plant, pc, s, bs = scene([[-MID + dx, dy, AX_F + 0.024]], fixture=True, yaw=yaw); q = bs[0]; port = plant.get_applied_spatial_force_input_port(); lc = q.default_com(); c0 = plant.EvalBodyPoseInWorld(pc, q).multiply(lc); want = [math.cos(yaw), math.sin(yaw), 0]
        for i in range(800):                                     # the hand speaks every 2 ms, lets go after 1.6 s
            x = plant.EvalBodyPoseInWorld(pc, q); v = plant.EvalBodySpatialVelocityInWorld(pc, q); w = v.rotational(); r = x.rotation().multiply(lc); f, tq = hand(0, M, x.translation() + r, c0, x.rotation().col(0), want, v.translational() + np.cross(w, r), w, c0[2] - 0.020*0.002*i)
            e = ExternallyAppliedSpatialForce(); e.body_index = q.index(); e.p_BoBq_B = lc; e.F_Bq_W = SpatialForce(tq, f); port.FixValue(pc, [e]); s.AdvanceTo(0.002*(i + 1))
        port.FixValue(pc, []); s.AdvanceTo(3.0); return max(abs(k[2] - AX_F) for k in ends(plant.EvalBodyPoseInWorld(pc, q)))
    v = drop(); check("set down straight, it is seated", v*1000, v < 3e-4, "mm off in height, the worse end", "< 0.3")
    steps = [0, 1, 1.5, 2, 2.5, 3, 5]; side = {k: bool(drop(dy=k/1000) < 3e-4) for k in steps}; along = {k: bool(drop(dx=k/1000) < 3e-4) for k in steps}
    note("seated or wedged, by error across", {str(k): "seated" if x else "wedged" for k, x in side.items()}); note("seated or wedged, by error along", {str(k): "seated" if x else "wedged" for k, x in along.items()})
    check("5 mm too far along, it wedges", 5, not along[5], "mm of error", "not seated")
json.dump(R, open(f"{OUT}/tests_job_{SIM}.json", "w"), indent=1); bad = [r for r in R if r.get("ok") is False]; print(f"{SIM}: {sum('ok' in r for r in R) - len(bad)} of {sum('ok' in r for r in R)} checks pass"); sys.exit(1 if bad else 0)
