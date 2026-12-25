"""px.py: runs a USD stage in PhysX on the CPU, without Isaac Sim (pip install ovphysx physx-usd-schemas newton-usd-schemas). Used by test_usd.py."""
import os, numpy as np, ovphysx, ovstage
from ovphysx import PhysX
from ovphysx.population import physics_population_descs
from ovphysx.samples.python_samples.schema_support import physx_schema_paths
from ovphysx.types import SimObjectType as O
_up = [False]


class Px:
    """One stage in PhysX. q("door") reads a joint, push("door", N) loads a joint, force(path, xyz) loads a body for one step."""

    def __init__(s, text, dt=1/240):
        if not _up[0]: PhysX.set_cpu_mode(True); ovstage.population.register_usd_schemas([*map(str, physx_schema_paths()), str(ovphysx.newton_schema_root())]); _up[0] = True
        s.dt, s.t = dt, 0.0; s.stage = ovstage.Stage("s"); ovstage.population.open_usd_from_string_with_desc(s.stage, text, ordinal=1, time=ovstage.population.DEFAULT_TIME, descs=physics_population_descs(rendering=True)); s.stage.advance_write_floor(ordinal=1).wait()
        s.px = PhysX(); s.px.wait_task(s.px.attach_ovstage(s.stage, read_ordinal=1))

    def close(s): s.px.wait_task(s.px.detach_ovstage()); s.px.destroy(); s.stage.destroy()

    def read(s, kind, attr, pattern=None):
        out = {}
        with s.px.read_sync(kind, [attr], **({"pattern": pattern} if pattern else {})) as r:
            for g in r.groups:
                for p, v in zip(r.dictionary.get_path_strings(g.prim_list), g.tensors[0].numpy()): out[p] = np.array(v, float)
        return out

    def write(s, kind, attr, pattern, v):
        with s.px.write_sync(kind, [attr], pattern=pattern) as w:
            for g in w.groups: a = g.tensors[0]; a.assign(np.broadcast_to(np.asarray(v, np.float32), a.numpy().shape).astype(np.float32)); w.commit_sync(g)

    def joints(s, attr="jointPosition"): return {p: float(np.ravel(v)[0]) for p, v in s.read(O.ARTICULATION_JOINT, attr).items()}
    def push(s, joint, N): s.write(O.ARTICULATION_JOINT, "jointActuationForce", joint, N)
    def step(s, n=1):
        for _ in range(n): s.px.step_sync(s.dt); s.t += s.dt
