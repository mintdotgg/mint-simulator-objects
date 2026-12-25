"""osfp.py: an OSFP optical transceiver with a pull tab, and the cage it clicks into, as MJCF. The latch is mechanical: two spring flaps in the cage drop into pockets in the module, the tab's ramps lift them out.
Main sizes from the public OSFP Module Specification Rev 5.0 (figures 3-2, 3-6, 3-22, 3-25, 5-4, 5-6, 5-19, 5-21). Written in mm here, metres in the file.
X is the way in, x = 0 is the forward stop, Z is up, z = 0 the underside of the module. Not a maker's product: heat sink, tab and inside are plain shapes, and both latch flaps sit at the same height."""
W, H = 22.58, 13.0; FRONT = -88.9; NOSE = 11.5                       # module: width, height, front face, length of the nose beyond the stop
PW, PH = 22.88, 13.30; MOUTH = -68.4; BACK = 22.0                    # port: inside width and height, mouth, back wall
TIP, PLANE, REACH, FLEN = -44.80, -44.59, 0.95, 9.0                  # flap tip in the cage, latch plane in the module, how far the flap stands in, its length
ZF, HF, DEEP, STROKE = 4.08, 2.75, 0.85, 2.6                         # flap: middle height, height; depth of the pocket; travel of the tab
P0 = dict(flap_N=5.0, contact_N=25.0, contact_mu=0.30, tab_spring_N=2.0, body_mass=0.110)
Y, PO = W/2, W/2 - DEEP                                           # the release ramps stand 0.09 proud of each side: figure 3-23 allows 22.78 over both
g = lambda *v: " ".join(f"{x:.6g}" for x in v)


def box(n, x0, x1, y0, y1, z0, z1, m, c="part", **k): return f'<geom name="{n}" type="box" size="{g((x1-x0)/2e3, (y1-y0)/2e3, (z1-z0)/2e3)}" pos="{g((x0+x1)/2e3, (y0+y1)/2e3, (z0+z1)/2e3)}" material="{m}" class="{c}"' + "".join(f' {a}="{b}"' for a, b in k.items()) + "/>"


def mjcf(module_x=0.0, **over):
    """module_x: where the module starts, in mm from its seated place (-90 is outside the port)."""
    p = dict(P0, **over); M = [box("core", FRONT, 0, -PO, PO, 0, H, "zinc")]; wz0, wz1 = ZF - 0.80, ZF + 0.80
    for s, n in ((1, "l"), (-1, "r")):
        side = lambda tag, x0, x1, z0, z1, y=Y: M.append(box(f"side_{n}_{tag}", x0, x1, *sorted((s*PO, s*y)), z0, z1, "zinc"))
        side("front", FRONT, PLANE - 9.3, 0, H); side("under", PLANE - 9.3, PLANE, 0, 1.05); side("over", PLANE - 9.3, PLANE, 7.90, H); side("low", PLANE, 0, 0, wz0); side("high", PLANE, 0, wz1, H); side("mid", PLANE + 5.6, 0, wz0, wz1, Y - 0.06)
    M += [box("lip_top", 0, NOSE, -Y + 0.3, Y - 0.3, 9.6, 11.6, "zinc"), box("lip_bottom", 0, 9.62, -Y + 0.8, Y - 0.8, 0, 1.0, "zinc"), '<geom name="card" type="mesh" mesh="card" material="card" class="part" friction="%g 0.001 0.0001"/>' % p["contact_mu"]]
    M += [box(f"fin_{i}", -68, -4, y - 0.3, y + 0.3, H - 0.02, H + 0.0, "dark", "look") for i, y in enumerate((-8.4, -5.6, -2.8, 0, 2.8, 5.6, 8.4))] + [box("optic_a", FRONT - 0.1, FRONT + 0.1, -8.6, -1.2, 3, 10, "dark", "look"), box("optic_b", FRONT - 0.1, FRONT + 0.1, 1.2, 8.6, 3, 10, "dark", "look")]
    x = PLANE + 0.10; yr = Y + 0.09; ramp = [(x, PO), (x + 1.20, yr), (x + 2.2, yr), (x + 3.0, PO)]; T = [box("tab_strip_l", FRONT - 26, FRONT - 0.3, 9.2, 10.9, 5.2, 7.2, "tab"), box("tab_strip_r", FRONT - 26, FRONT - 0.3, -10.9, -9.2, 5.2, 7.2, "tab"), box("tab_grip", FRONT - 36, FRONT - 26, -10.9, 10.9, 4.6, 7.8, "tab")]
    mesh = lambda n, P: f'<mesh name="{n}" vertex="{"  ".join(g(*(q/1e3 for q in v)) for v in P)}"/>'
    A = [mesh("ramp_l", [(a, b, z) for a, b in ramp for z in (wz0 + 0.1, wz1 - 0.1)]), mesh("ramp_r", [(a, -b, z) for a, b in ramp for z in (wz0 + 0.1, wz1 - 0.1)]), mesh("card", [(a, b, z) for a, h in ((-1, 0.5), (9.2, 0.5), (9.8, 0.12)) for b in (-9.6, 9.6) for z in (4.4 - h, 4.4 + h)])]
    T += [f'<geom name="ramp_{n}" type="mesh" mesh="ramp_{n}" material="tab" class="part" friction="0.12 0.001 0.0001"/>' for n in "lr"]
    t = 0.6; C = [box("cage_bottom", MOUTH, BACK, -PW/2 - t, PW/2 + t, -0.15 - t, -0.15, "cage"), box("cage_top", MOUTH, BACK, -PW/2 - t, PW/2 + t, PH - 0.15, PH - 0.15 + t, "cage"), box("cage_back", BACK, BACK + t, -PW/2 - t, PW/2 + t, -0.75, PH + 0.45, "cage")]
    for s, n in ((1, "l"), (-1, "r")):
        a, b = sorted((s*PW/2, s*(PW/2 + t))); x0 = TIP - FLEN - 0.4; x1 = TIP + 0.6; z0, z1 = ZF - HF/2 - 0.4, ZF + HF/2 + 0.4
        C += [box(f"cage_{n}_1", MOUTH, x0, a, b, -0.15, PH - 0.15, "cage"), box(f"cage_{n}_2", x1, BACK, a, b, -0.15, PH - 0.15, "cage"), box(f"cage_{n}_3", x0, x1, a, b, -0.15, z0, "cage"), box(f"cage_{n}_4", x0, x1, a, b, z1, PH - 0.15, "cage")]
        a, b = sorted((s*(PW/2 - 1.10), s*PW/2)); C.append(box(f"stop_{n}", 0, 1.5, a, b, 1.0, 6.3, "cage"))
    C += [box("conn_top", 4.0, BACK, -10.4, 10.4, 6.3, 7.4, "dark"), box("conn_bottom", 4.0, BACK, -10.4, 10.4, 1.4, 2.5, "dark"), box("conn_back", 11.2, BACK, -10.4, 10.4, 2.5, 6.3, "dark")]
    import math; a0 = math.asin(REACH/FLEN); kf = p["flap_N"]*(FLEN/1e3)/(0.80/FLEN); F = ""
    fx, fy, fz = FLEN/1e3, 0.0002, HF/1e3; fm = 7850*fx*fy*fz; fi = (fm*(fy*fy + fz*fz)/12, fm*(fx*fx + fz*fz)/12, fm*(fx*fx + fy*fy)/12)      # a flap: spring steel, 9 x 0.2 x 2.75 mm, 0.04 g
    for s, n in ((1, "l"), (-1, "r")):                               # a flap: hinged at the mouth side, its tip stands 0.95 mm into the port
        F += f'''
      <body name="flap_{n}" pos="{g((TIP - FLEN*math.cos(a0))/1e3, s*PW/2e3, ZF/1e3)}" euler="0 0 {-s*a0:.6g}">
        <inertial mass="{fm:.6g}" pos="{g(FLEN/2e3, s*0.0001, 0)}" diaginertia="{g(*fi)}"/>
        <joint name="flap_{n}" type="hinge" axis="0 0 {s}" range="0 0.3" stiffness="{kf:.5g}" damping="0.0002" armature="2e-7" solreflimit="0.0006 1" solimplimit="0.99 0.9995 0.0001"/>
        <geom name="flap_{n}" type="box" size="{g(FLEN/2e3, 0.0001, HF/2e3)}" pos="{g(FLEN/2e3, s*0.0001, 0)}" material="spring" class="part" friction="0.12 0.001 0.0001"/>
      </body>'''
    K = p["contact_N"]/0.0003; Q = ""; cm = 8800*math.pi*0.0006**2*0.0184; ci = (cm*(0.0184**2/12 + 0.0006**2/4), cm*0.0006**2/2)      # a contact row: a copper alloy bar 18.4 mm long, 1.2 mm thick
    for s, n in ((1, "top"), (-1, "bottom")):                        # the connector's contact rows: sprung bars that the card pushes 0.3 mm apart
        Q += f'''
      <body name="contacts_{n}" pos="{g(0.0050, 0, 0.0044 + s*0.0008)}"><inertial mass="{cm:.6g}" pos="0 0 0" diaginertia="{g(ci[0], ci[1], ci[0])}"/>
        <joint name="contacts_{n}" type="slide" axis="0 0 {s}" range="0 0.0008" stiffness="{K:.6g}" damping="8" armature="0.004" solreflimit="0.0006 1"/>
        <geom name="contacts_{n}" type="capsule" size="0.0006" fromto="0 -0.0092 0 0 0.0092 0" material="gold" class="part" friction="{p["contact_mu"]:.4g} 0.001 0.0001"/></body>'''
    m = p["body_mass"]; I = lambda a, b: m*(a*a + b*b)/12e6; X = 0.5*(FRONT + 0)/1e3; J = "\n        ".join
    return f'''<mujoco model="osfp">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.0002" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <default><default class="part"><geom condim="4" friction="0.15 0.001 0.0001" solref="0.0006 1" solimp="0.99 0.9995 0.00005"/></default><default class="look"><geom contype="0" conaffinity="0"/></default></default>
  <asset><material name="zinc" rgba="0.70 0.72 0.74 1" specular="0.7" shininess="0.6"/><material name="dark" rgba="0.12 0.13 0.14 1"/><material name="card" rgba="0.10 0.36 0.22 1"/><material name="tab" rgba="0.90 0.42 0.10 1"/><material name="cage" rgba="0.80 0.82 0.84 1"/><material name="spring" rgba="0.93 0.76 0.28 1"/><material name="gold" rgba="0.90 0.72 0.25 1"/>
    {" ".join(A)}</asset>
  <worldbody>
    <body name="cage">
        {J(C)}{F}{Q}
    </body>
    <body name="module" pos="{g(module_x/1e3, 0, 0)}"><freejoint name="module"/><inertial mass="{m:.5g}" pos="{g(X, 0, H/2e3)}" diaginertia="{g(I(W, H), I(88.9, H), I(88.9, W))}"/>
        {J(M)}
        <site name="push" pos="{g(FRONT/1e3, 0, H/2e3)}" size="0.0005" rgba="0 0 0 0"/>
      <body name="tab"><inertial mass="0.006" pos="{g((FRONT - 15)/1e3, 0, 0.006)}" diaginertia="4e-7 1e-6 1e-6"/>
        <joint name="tab" type="slide" axis="-1 0 0" range="0 {STROKE/1e3:.5g}" stiffness="{p["tab_spring_N"]/0.0052:.5g}" springref="{-STROKE/1e3:.5g}" damping="0.4" armature="0.001" solreflimit="0.001 1"/>
        {J(T)}
        <site name="grip" pos="{g((FRONT - 31)/1e3, 0, 0.0062)}" size="0.0005" rgba="0 0 0 0"/>
      </body>
    </body>
  </worldbody>
  <contact><exclude body1="cage" body2="flap_l"/><exclude body1="cage" body2="flap_r"/><exclude body1="cage" body2="contacts_top"/><exclude body1="cage" body2="contacts_bottom"/><exclude body1="module" body2="tab"/><exclude body1="cage" body2="tab"/></contact>
</mujoco>
'''


if __name__ == "__main__": open("osfp.xml", "w").write(mjcf()); open("osfp_outside.xml", "w").write(mjcf(-90))
