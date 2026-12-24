"""busway_joint.py: the joint between two hung sections of overhead track busway, as MJCF for MuJoCo. Everything comes from the numbers below.

What is in it: two 3 m aluminium sections, each on two threaded rods; top and bottom housing coupler with 12 set screws each; the two halves of the bus connector
(an insulating plate with two copper blades); the lever tool that presses them home. Every step works by contact: nothing snaps into place by a rule.

Order of work, as the manual gives it ([M] PDF p. 9 steps 3 to 6 and p. 12):
  hang both sections and butt them - centre the TOP coupler over the joint and tighten it - put one connector half in from below and press it SIDEWAYS into both sections
  with the lever tool, from one end to the other - the same with the second half - centre the BOTTOM coupler and tighten it.

Axes: x along the busway, the joint is at x = 0, section A lies at x < 0 and section B at x > 0; y to the side; z up, z = 0 is the underside of the housing. Sizes in mm, the file in metres.

Sources (sizes only; no drawing was copied, the inner profile is our own):
  [M] Starline 400T5 Global manual V8:       https://starlinepower.com/sites/default/files/files/DPC_BUS_Starline_Busway400T5G_Manual_V8.pdf
  [G] Starline T3-T5 selection guide, metric: https://starlinepower.com/sites/default/files/2025-03/BUS_T3-T5-Track-Busway-PSG_Metric_T3-Joint-Kit_Corrections_R2%20(1).pdf
  [U] Starline 400T5 US manual V8:            https://starlinepower.com/sites/default/files/files/DPC_BUS_Starline_Busway_400T5_US_Manual_V8_0.pdf
"""
import math

# ---- PUBLISHED ------------------------------------------------------------------------------------------------------------------------------------------------
W, H = 110.74, 128.27        # housing, width and height over its rails          [M] PDF p. 9 (printed 15), cross section 4.360 x 5.050 in
LEN, MASS = 3000.0, 21.3     # one section: length in mm, kg with 4 poles         [G] PDF p. 70 (printed 4.23), 400 A global system
SCREWS = 12                  # set screws in each of the two couplers, 24 in all  [G] PDF p. 132 (printed 4.85); [M] PDF p. 12 (printed 20)
TORQUE = 6.8                 # N m on each set screw = 60 in-lb                   [U] PDF p. 9 (printed 14), step 9
CU_BACK = 25.4               # the copper starts at least 1 in. inside the end    [M] PDF p. 13 (printed 22)
ROD = 12.0                   # M12 threaded rod                                   [G] PDF p. 129 (printed 4.82)
SPAN = 3000.0                # largest hanger spacing allowed                     [M] PDF p. 12 (printed 21)
TOOL_KG, TOOL_TURN = 1.4, 90 # lever tool: kg, degrees of turn                    [G] PDF p. 132 (printed 4.85)

# ---- NOT PUBLISHED: OUR ESTIMATES. Put your own measured part in here and run the test again -------------------------------------------------------------------
P0 = dict(
    coupler_len=200.0,       # mm. The smaller T3 coupler is published with 152 mm ([G] PDF p. 42), the T5 one is not
    play=0.5,                # mm between coupler and rail, on every side: a sliding fit between two extrusions
    edge=2.0,                # mm, rounding at the ends of the coupler hooks: this is all its lead-in
    blade_len=200.0, blade_w=20.0, blade_t=3.2,   # mm, one copper blade: along the busway, into the channel, thickness
    throat=5.6, lip=3.0,     # mm, height of the busbar channel, and radius of its lips. The mouth is throat + 2 lip = 11.6 high
    leaf_gap=0.6,            # mm between the two spring leaves in an empty channel
    leaf_N=150.0,            # N, one leaf on the blade, per section (300 N on one blade end)
    mu_copper=0.30, mu_alu=0.30, mu_screw=0.40, mu_plastic=0.20,
    nut=0.20,                # torque coefficient: clamp force = torque / (nut x 6.35 mm), so 5.4 kN at 6.8 N m
    hang_x=(750.0, 2250.0),  # mm from the joint: the two hangers of each section
    rod_len=500.0,           # mm of free rod. It gives the side stiffness of a hanger, 12 E I / L^3
    hang_kz=500.0,           # N/mm, one hanger up and down (rod, nut and the strut it hangs on)
    connector_kg=0.39, top_kg=0.55, bottom_kg=0.64,   # from volume and density
    tool_play=0.4, tool_arm=300.0, tool_off=4.0, tool_more=1.2,   # mm: play of the collar, length of the lever, pivot off the middle, how much further the bar could push than needed
)
YF = 28.0                    # half the clear width between the two rows of channels: the face where the connector plate stops
ZC = {+1: (88.0, 50.0), -1: (82.0, 36.0)}         # heights of the channels. The halves are keyed ([M] PDF p. 9 step 5); that the two sides differ in height is our way to do it
PLATE_T, PLATE_L, PLATE_Z = 6.0, 180.0, (22.0, 104.0)   # connector plate: thickness, length, lower and upper edge
RAIL = dict(web=(42.0, 45.0), tip=27.0, t=3.0, h=12.0)  # hanger rails: |y| of the web, |y| of the flange tip, thickness, height
WALL, SLOT = 3.0, 26.0       # wall thickness; half width of the open slot underneath
SPACER = (44.0, 43.0, 90.0)  # block on the bottom coupler that stands between the two connector plates: length, width, top edge. Drawn in [M] PDF p. 9 and 12, not explained there
SX = (30.0, 57.5, 85.0)      # set screws: distance from the middle of the coupler
SCREW_K = 1e7                # N/m, how stiff a screw, its thread and the rail are together
clamp = lambda Nm, p=P0: Nm/(p["nut"]*0.00635)          # N, clamp force of one screw at a torque. 6.35 mm: a 1/4 in. screw, because [U] asks for a 1/8 in. hex key
G = 9.81
g = lambda *v: " ".join(f"{x:.6g}" for x in v)


def box(n, x, y, z, mat, cls="move", **k):
    """A box from its limits in mm."""
    return (f'<geom name="{n}" class="{cls}" type="box" size="{g(*(abs(b - a)/2e3 for a, b in (x, y, z)))}" pos="{g(*((a + b)/2e3 for a, b in (x, y, z)))}" material="{mat}"'
            + "".join(f' {a}="{b}"' for a, b in k.items()) + "/>")


def bar(n, x0, x1, y, z, r, mat, cls="touch", **k):
    """A round bar along x that ends at x0 and x1: line contact with two points, and its round ends are the lead-in."""
    return (f'<geom name="{n}" class="{cls}" type="capsule" size="{g(r/1e3)}" fromto="{g((x0 + r)/1e3, y/1e3, z/1e3, (x1 - r)/1e3, y/1e3, z/1e3)}" material="{mat}"'
            + "".join(f' {a}="{b}"' for a, b in k.items()) + "/>")


def rot(roll, pitch, yaw):
    """Rotation matrix from degrees. pitch > 0: the far end of section B hangs lower."""
    a, b, c = (math.radians(v) for v in (roll, pitch, yaw)); ca, sa, cb, sb, cc, sc = math.cos(a), math.sin(a), math.cos(b), math.sin(b), math.cos(c), math.sin(c)
    return [[cc*cb, cc*sb*sa - sc*ca, cc*sb*ca + sc*sa], [sc*cb, sc*sb*sa + cc*ca, sc*sb*ca - cc*sa], [-sb, cb*sa, cb*ca]]


def quat(R):
    w = math.sqrt(max(0.0, 1 + R[0][0] + R[1][1] + R[2][2]))/2
    return (w, (R[2][1] - R[1][2])/(4*w), (R[0][2] - R[2][0])/(4*w), (R[1][0] - R[0][1])/(4*w))


def section(name, s, p, pos, q, leaves=True):
    """One hung section. s = -1: it lies at x < 0 (A); s = +1: x > 0 (B)."""
    X = tuple(sorted((0.0, s*LEN))); w0, w1 = RAIL["web"]; tip, t, h = RAIL["tip"], RAIL["t"], RAIL["h"]; out = W/2; M = []; F = ""
    M.append(box(f"{name}_deck", X, (-out, out), (H - h - WALL, H - h), "alu", "house"))
    for q_, n in ((1, "l"), (-1, "r")):
        side = lambda tag, a, b, z0, z1, mat="alu", cls="house": M.append(box(f"{name}_{tag}_{n}", X, tuple(sorted((q_*a, q_*b))), (z0, z1), mat, cls))
        side("wall", out - WALL, out, h, H - h - WALL); side("floor", SLOT, out - WALL, h, h + WALL)
        side("web_low", w0, w1, t, h); side("flange_low", tip, w1, 0, t); side("web_top", w0, w1, H - h, H - t); side("flange_top", tip, w1, H - t, H)
        for a, b in ((60, 64), (88, 92)): M.append(box(f"{name}_line_{n}_{a}", X, tuple(sorted((q_*(out - 0.5), q_*(out + 0.05)))), (a, a + 1.2), "line", "look"))
        T, r = p["throat"]/2, p["lip"]
        for i, zc in enumerate(ZC[q_]):
            for u, un in ((1, "up"), (-1, "dn")):                       # the channel: round lips at the mouth, flat walls behind them
                M.append(bar(f"{name}_lip_{n}{i}_{un}", X[0], X[1], q_*(YF + r), zc + u*(T + r), r, "insulator", "house"))
                M.append(box(f"{name}_chan_{n}{i}_{un}", X, tuple(sorted((q_*(YF + r), q_*(out - WALL)))), tuple(sorted((zc + u*T, zc + u*(T + 3.2)))), "insulator", "house"))
                k = p["leaf_N"]/2/((p["blade_t"] - p["leaf_gap"])/2e3)          # each leaf is two pieces, so that it can follow a blade that comes in at an angle
                xa, xb = CU_BACK + 1.0, p["blade_len"]/2 - 2.0; m_ = (xa + xb)/2
                for j, (a, b) in enumerate(((xa, m_ - 1), (m_ + 1, xb)) if leaves else ()):
                    F += f'''
      <body name="{name}_leaf_{n}{i}_{un}{j}" pos="{g(s*(a + b)/2e3, q_*(YF + 11)/1e3, (zc + u*(p["leaf_gap"]/2 + 3))/1e3)}" gravcomp="1"><inertial mass="0.02" pos="0 0 0" diaginertia="2e-6 2e-6 2e-6"/>
        <joint name="{name}_leaf_{n}{i}_{un}{j}" type="slide" axis="0 0 {u}" range="0 {(T - p["leaf_gap"]/2 + 0.1)/1e3:.5g}" stiffness="{k:.6g}" damping="25" armature="0.05"/>
        {bar(f"{name}_leaf_{n}{i}_{un}{j}", -(b - a)/2, (b - a)/2, 0, 0, 3.0, "copper", "house")}</body>'''
            M.append(box(f"{name}_bar_{n}{i}", tuple(sorted((s*CU_BACK, s*(LEN - CU_BACK)))), tuple(sorted((q_*(out - WALL - 2), q_*(out - WALL)))), (zc - T, zc + T), "copper", "look"))
        for z_, c in ((14.0, "lo"), (H - h - 2.0, "hi")):                 # the two end faces meet in four points
            M.append(f'<geom name="{name}_face_{n}_{c}" class="face" type="sphere" size="0.003" pos="{g(s*0.003, q_*0.0500, z_/1e3)}"/>' if s < 0 else box(f"{name}_face_{n}_{c}", (0, 6), (q_*50 - 5, q_*50 + 5), (z_ - 5, z_ + 5), "alu", "face"))
            M.append(f'<site name="{name}_end_{n}_{c}" pos="{g(0, q_*w1/1e3, (0 if c == "lo" else H)/1e3)}" size="0.001" rgba="0 0 0 0"/>')
    I = (MASS*0.046**2, MASS*(LEN**2/12e6 + 0.040**2), MASS*(LEN**2/12e6 + 0.036**2)); J = "\n      ".join
    return f'''
    <body name="{name}" pos="{g(*(v/1e3 for v in pos))}" quat="{g(*q)}"><freejoint name="{name}"/><inertial mass="{MASS}" pos="{g(s*LEN/2e3, 0, 0.064)}" diaginertia="{g(*I)}"/>
      {J(M)}{F}
    </body>'''


def coupler(name, top, p, x, q=None):
    """Top or bottom housing coupler: a plate over the two rails, a hook inside each rail, 6 screws from each side."""
    L = p["coupler_len"]/2; c, r = p["play"], p["edge"]; w0, w1 = RAIL["web"]; tip, t = RAIL["tip"], RAIL["t"]; out = W/2; M = []; S = ""; e = 0.06
    v = (lambda z: H - z) if top else (lambda z: z); rng = lambda a, b: tuple(sorted((v(a), v(b)))); X = (-L, L)       # heights counted from the rail face
    XS = (-L + 4, L - 4); both = lambda n, y, z: M.extend((box(n, X, y, z, "coupler", "look"), box(n + "_solid", XS, y, z, "coupler", "touch")))
    both(f"{name}_plate", (-out, out), rng(-c - 6, -c - e))
    for s, n in ((1, "l"), (-1, "r")):
        y = lambda a, b: tuple(sorted((s*a, s*b)))
        both(f"{name}_skirt_{n}", y(w1 + 1.0, out), rng(-c - e, 11.0)); both(f"{name}_leg_{n}", y(tip - 5.0, tip - 1.0), rng(-c - e, t + c + 4.0))
        M.append(box(f"{name}_hook_{n}", X, y(tip - 1.0, w0 - c - 0.1), rng(t + c + e, t + c + 4.0), "coupler", "look"))
        M.append(bar(f"{name}_over_{n}", -L, L, s*36.0, v(-c - r), r, "coupler", friction=f'{p["mu_alu"]} 0.001 0.0001'))                       # on the flange, from outside
        M.append(bar(f"{name}_under_{n}", -L, L, s*(w0 - c - r), v(t + c + r), r, "coupler", friction=f'{p["mu_alu"]} 0.001 0.0001'))            # in the corner of flange and web, from inside
        for i, sx in enumerate((-SX[2], -SX[1], -SX[0], SX[0], SX[1], SX[2])):
            S += f'''
      <body name="{name}_screw_{n}{i}" pos="{g(sx/1e3, s*(w1 + 1.0)/1e3, v(6.5)/1e3)}"><inertial mass="0.004" pos="0 0 0" diaginertia="1e-7 1e-7 1e-7"/>
        <joint name="{name}_screw_{n}{i}" type="slide" axis="0 {-s} 0" range="0 0.004" armature="2" damping="100"/>
        <geom class="touch" name="{name}_tip_{n}{i}" type="sphere" size="0.003" pos="0 {s*0.003:.4g} 0" friction="{p["mu_screw"]} 0.001 0.0001" material="dark"/>
        <geom class="look" type="cylinder" size="0.0032 0.0056" pos="0 {s*0.0060:.4g} 0" quat="0.7071 0.7071 0 0" material="dark"/></body>'''
    if not top:
        lx, ly, zt = SPACER; f = f'{p["mu_plastic"]} 0.001 0.0001'
        M += [box(f"{name}_spacer_a", (-lx/2 + 5, lx/2 - 5), (-ly/2, ly/2), (-c, zt), "spacer", "move", friction=f), box(f"{name}_spacer_b", (-lx/2, lx/2), (-ly/2 + 5, ly/2 - 5), (-c, zt), "spacer", "move", friction=f)]
        M += [f'<geom name="{name}_spacer_{i}" class="move" type="cylinder" size="0.005" fromto="{g(a*(lx/2 - 5)/1e3, b*(ly/2 - 5)/1e3, -c/1e3, a*(lx/2 - 5)/1e3, b*(ly/2 - 5)/1e3, zt/1e3)}" material="spacer" friction="{f}"/>' for i, (a, b) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1)))]
    m = p["top_kg"] if top else p["bottom_kg"]; zc = v(3.0)
    return f'''
    <body name="{name}" pos="{g(x/1e3, 0, -c/1e3)}"><freejoint name="{name}"/><inertial mass="{m}" pos="{g(0, 0, zc/1e3)}" diaginertia="{g(m*0.0012, m*0.0036, m*0.0044)}"/>
      {(chr(10) + "      ").join(M)}{S}
    </body>'''


def connector(name, s, p, pos, keys=None):
    """One half: an insulating plate with two copper blades. s = +1 for the side at y > 0. Frame: at home the body sits at the origin. keys: blade heights, if it is the half of the other side."""
    M = [box(f"{name}_plate", (-PLATE_L/2, PLATE_L/2), tuple(sorted((s*(YF - PLATE_T), s*YF))), PLATE_Z, "plate", friction=f'{p["mu_plastic"]} 0.001 0.0001')]; t, w, L = p["blade_t"], p["blade_w"], p["blade_len"]/2; f = f'{p["mu_copper"]} 0.001 0.0001'
    for i, zc in enumerate(keys or ZC[s]):
        M.append(box(f"{name}_blade_{i}", (-L, L), tuple(sorted((s*YF, s*(YF + w - t/2)))), (zc - t/2, zc + t/2), "copper", friction=f)); M.append(bar(f"{name}_nose_{i}", -L - t/2, L + t/2, s*(YF + w - t/2), zc, t/2, "copper", "move", friction=f))
        M.append(box(f"{name}_wrap_{i}", (-22, 22), tuple(sorted((s*YF, s*(YF + w - 1)))), (zc - t/2 - 0.15, zc + t/2 + 0.15), "dark", "look"))
        M.append(box(f"{name}_clip_{i}", (-7, 7), tuple(sorted((s*(YF - PLATE_T - 0.2), s*(YF + 5)))), (zc - 4, zc + 4), "steel", "look"))
    m = p["connector_kg"]
    return f'''
    <body name="{name}" pos="{g(*(v/1e3 for v in pos))}"><freejoint name="{name}"/><inertial mass="{m}" pos="{g(0, s*0.032, 0.066)}" diaginertia="{g(m*0.0009, m*0.0034, m*0.0031)}"/>
      {(chr(10) + "      ").join(M)}
    </body>'''


def tool(p, pos, turned=False):
    """The lever tool: a collar that goes round the housing from below, and a flat bar with round edges that stands in the slot. Turning the lever pushes a connector half sideways until its plate
    stops on the channels; the collar takes the push back into the same housing, so that a hung section is not pushed aside. It pushes towards +y; turned round by 180 degrees, towards -y."""
    c = W/2 + p["tool_play"]; o = p["tool_off"]; r = 5.0; hw = YF - PLATE_T + p["tool_play"] + p["tool_more"] - o; f = f'{p["mu_plastic"]} 0.001 0.0001'; J = "\n      ".join
    C = [box("collar_plate", (-35, 35), (-c - 6, c + 6), (-7, 0), "tool"), box("collar_l", (-35, 35), (c, c + 6), (-7, 45), "tool"), box("collar_r", (-35, 35), (-c - 6, -c), (-7, 45), "tool")]
    B = [box("bar", (-hw + r, hw - r), (-r + 0.2, r - 0.2), (-3, 96), "steel", friction=f)]                       # it pushes with the middle of its round edge, at the height of the two blades
    B += [f'<geom name="bar_{n}" class="move" type="capsule" size="{r/1e3}" fromto="{g(x/1e3, 0, 0.045, x/1e3, 0, 0.083)}" material="steel" friction="{f}"/>' for n, x in (("a", hw - r), ("b", r - hw))]
    B += ['<geom name="shaft" class="move" type="cylinder" size="0.010" fromto="0 0 -0.032 0 0 -0.003" material="steel"/>', f'<geom name="handle" class="move" type="capsule" size="0.010" fromto="0 0 -0.024 {p["tool_arm"]/1e3} 0 -0.024" material="steel"/>']
    return f'''
    <body name="tool" pos="{g(*(v/1e3 for v in pos))}" euler="0 0 {math.pi if turned else 0:.6g}"><freejoint name="tool"/><inertial mass="{TOOL_KG*0.45:.4g}" pos="0 0 0" diaginertia="0.0012 0.0005 0.0014"/>
      {J(C)}
      <body name="lever" pos="{g(0, o/1e3, 0)}"><inertial mass="{TOOL_KG*0.55:.4g}" pos="{g(p["tool_arm"]/3e3, 0, 0)}" diaginertia="0.0010 0.0070 0.0066"/>
        <joint name="lever" type="hinge" axis="0 0 1" range="0 {math.radians(TOOL_TURN):.6g}" damping="0.2" armature="0.004"/>
        {J(B)}
        <site name="grip" pos="{g(p["tool_arm"]/1e3, 0, -0.024)}" size="0.002" rgba="0 0 0 0"/>
      </body>
    </body>'''


def hanger(name, sec, x, pos, R, p):
    """Rod and plate. The rod is a spring in six directions: it bends sideways and turns, and hardly gives up and down."""
    EI, L = 205e9*math.pi*0.0101**4/64, p["rod_len"]/1e3; kx, kz, kr = 12*EI/L**3 + MASS*G/2/L, p["hang_kz"]*1e3, 4*EI/L; m = MASS/2
    at = [pos[i] + R[i][0]*x + R[i][2]*H for i in range(3)]; damp = lambda k, z: 2*z*math.sqrt(k*m)
    return f'''
    <body name="{name}" pos="{g(*(v/1e3 for v in at))}" gravcomp="1"><inertial mass="0.3" pos="0 0 0.1" diaginertia="0.004 0.004 0.0004"/>
      <joint name="{name}_x" type="slide" axis="1 0 0" stiffness="{kx:.6g}" damping="{damp(kx, 0.2):.4g}"/><joint name="{name}_y" type="slide" axis="0 1 0" stiffness="{kx:.6g}" damping="{damp(kx, 0.2):.4g}"/>
      <joint name="{name}_z" type="slide" axis="0 0 1" stiffness="{kz:.6g}" springref="{m*G/kz:.6g}" damping="{damp(kz, 0.2):.4g}"/><joint name="{name}_turn" type="ball" stiffness="{kr:.6g}" damping="8" armature="0.01"/>
      <geom class="look" type="box" size="0.040 0.040 0.002" pos="0 0 0.002" quat="{g(*quat(R))}" material="steel"/><geom class="look" type="cylinder" size="0.010 0.011" pos="0 0 0.015" material="steel"/>
      <geom class="look" type="cylinder" size="{g(ROD/2e3)}" fromto="0 0 0.004 0 0 {L:.6g}" material="steel"/>
    </body>'''


ALL = ("top", "bottom", "ab", "cn", "tool")
DONE = dict(top_x=0, bottom_x=0, ab=(0, 0, 0), cn=(0, 0, 0), parts=ALL[:4])            # every part in its place


def mjcf(offset=None, top_x=-180.0, bottom_x=-420.0, ab=(0, -35.0, -140.0), cn=(260.0, 33.0, -140.0), tool_at=(260.0, 0, -330.0), tool_turned=False, parts=ALL, held=True, tight=False, swap=False, dt=0.0005, extra="", **over):
    """offset: how section B hangs against section A at the joint, a dict of gap, y, z in mm and roll, pitch, yaw in degrees. top_x, bottom_x: where the couplers stand. ab, cn: place of the connector halves, in mm from home.
    held: loose parts are held in the air by welds named hold_*, to be switched off (data.eq_active) when a robot takes them. tight: adds a key "tight" with all screws at 6.8 N m.
    swap: the first half is the one for the other side. over: any of the estimates P0."""
    p = dict(P0, **over); o = dict(dict(gap=0, y=0, z=0, roll=0, pitch=0, yaw=0), **(offset or {})); R = rot(o["roll"], o["pitch"], o["yaw"]); c0 = (0, 0, H/2); I3 = rot(0, 0, 0)
    pb = [(o["gap"], o["y"], o["z"])[i] + c0[i] - sum(R[i][j]*c0[j] for j in range(3)) for i in range(3)]; lv = "ab" in parts or "cn" in parts; body = section("A", -1, p, (0, 0, 0), (1, 0, 0, 0), lv) + section("B", 1, p, pb, quat(R), lv); eq = ""; act = ""
    for sec, s, pos, Q in (("A", -1, (0, 0, 0), I3), ("B", 1, pb, R)):
        for i, x in enumerate(p["hang_x"]):
            n = f"hanger_{sec}{i + 1}"; body += hanger(n, sec, s*x, pos, Q, p); eq += f'\n    <weld name="{n}" body1="{n}" body2="{sec}" anchor="{g(s*x/1e3, 0, H/1e3)}" solref="0.002 1" solimp="0.99 0.9995 0.0001"/>'
    if "top" in parts: body += coupler("top", True, p, top_x)
    if "bottom" in parts: body += coupler("bottom", False, p, bottom_x)
    if "ab" in parts: body += connector("ab", 1, p, ab, ZC[-1] if swap else None)
    if "cn" in parts: body += connector("cn", -1, p, cn)
    if "tool" in parts: body += tool(p, tool_at, tool_turned)
    eq += '\n    <weld name="grip_B" body1="B" active="false" solref="0.002 1"/>'                       # switch on: a robot grips section B stiffly where it is
    if held: eq += "".join(f'\n    <weld name="hold_{n}" body1="{n}" solref="0.01 1"/>' for n in ("ab", "cn", "tool") if n in parts)
    for c in ("top", "bottom"):                                                       # a screw is turned in by ctrl millimetres and stays there, as a thread does. It meets the rail at about 1 mm; every further 0.1 mm adds 1 kN
        if c in parts: act += "".join(f'\n    <general name="{c}_screw_{n}{i}" joint="{c}_screw_{n}{i}" dyntype="filterexact" dynprm="0.01" gainprm="{SCREW_K/1e3:g}" biastype="affine" biasprm="0 {-SCREW_K:g} -2500" ctrllimited="true" ctrlrange="0 2.5"/>' for n in "lr" for i in range(6))
    strut = "".join(f'\n    <geom class="look" type="box" size="0.0205 0.30 0.0205" pos="{g(s*x/1e3, 0, (H + p["rod_len"] + 20.5)/1e3)}" material="steel"/>' for s in (-1, 1) for x in p["hang_x"]); n = act.count("<general"); key = f'\n  <keyframe><key name="tight" ctrl="{" ".join([f"{1 + clamp(TORQUE, p)/SCREW_K*1e3:.4g}"]*n)}"/></keyframe>' if tight else ""
    sens = "".join(f'\n    <framepos name="{n}_off" objtype="xbody" objname="{n}" reftype="xbody" refname="A"/>' for n in ("B",) + tuple(q for q in ("ab", "cn", "top", "bottom") if q in parts)) + '\n    <framequat name="B_turn" objtype="xbody" objname="B" reftype="xbody" refname="A"/>'      # how far each part is from its place, in metres
    return f'''<mujoco model="busway_joint">
  <!-- Made by busway_joint.py. Published sizes: housing 110.74 x 128.27 mm, 3 m, 21.3 kg, 24 set screws at 6.8 N m. The inner profile, play, springs and friction are estimates. CC0. -->
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{dt:g}" integrator="implicitfast" cone="elliptic" impratio="10" iterations="60" ls_iterations="30"/>
  <size memory="64M"/>
  <statistic center="0 0 0.02" extent="0.7"/>
  <visual><global azimuth="62" elevation="20"/></visual>
  <default>
    <joint solreflimit="0.001 1" solimplimit="0.99 0.9995 0.0001"/>
    <geom solref="0.001 1" solimp="0.99 0.9995 0.0001" friction="0.10 0.001 0.0001"/>
    <default class="house"><geom contype="1" conaffinity="2" group="0"/></default>
    <default class="move"><geom contype="2" conaffinity="3" group="0"/></default>
    <default class="touch"><geom contype="2" conaffinity="3" group="3"/></default>
    <default class="face"><geom contype="4" conaffinity="4" group="3"/></default>
    <default class="look"><geom contype="0" conaffinity="0" group="1" mass="0"/></default>
  </default>
  <asset>
    <material name="alu" rgba="0.70 0.72 0.75 1" specular="0.5" shininess="0.5"/><material name="coupler" rgba="0.47 0.51 0.57 1" specular="0.5" shininess="0.5"/><material name="line" rgba="0.50 0.52 0.55 1"/>
    <material name="insulator" rgba="0.90 0.90 0.87 1"/><material name="copper" rgba="0.80 0.44 0.24 1" specular="0.7" shininess="0.6"/><material name="plate" rgba="0.70 0.75 0.81 1"/><material name="spacer" rgba="0.93 0.55 0.15 1"/><material name="tool" rgba="0.78 0.70 0.45 1"/>
    <material name="dark" rgba="0.15 0.16 0.18 1"/><material name="steel" rgba="0.58 0.60 0.62 1" specular="0.6" shininess="0.6"/>
  </asset>
  <worldbody>{strut}{body}{extra}
  </worldbody>
  <equality>{eq}
  </equality>
  <actuator>{act}
  </actuator>
  <sensor>{sens}
  </sensor>{key}
</mujoco>
'''


if __name__ == "__main__":
    open("busway_joint.xml", "w").write(mjcf())                                                                        # both sections hung, couplers waiting on section A, connector and tool held beside the joint
    open("busway_joint_done.xml", "w").write(mjcf(**DONE, held=False, tight=True))   # the finished joint; key "tight" turns the 24 screws to 6.8 N m
