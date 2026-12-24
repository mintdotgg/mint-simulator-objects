"""Sizes of the camshaft loading job, in metres: a small four-cylinder engine in general dimensions, no customer's drawing. The shaft lies along X; its origin is on the axis, halfway between cylinders 2 and 3."""
BORE = 0.088                                                     # cylinder spacing
CYL = [(-1.5 + i)*BORE for i in range(4)]
R_CORE, R_J, R_BASE, R_NOSE, LIFT = 0.011, 0.0125, 0.016, 0.006, 0.009
W_J, W_LOBE, X_LOBE = 0.020, 0.015, 0.0195                       # journal width, lobe width, lobe centre from the cylinder centre
X0, X1 = -0.197, 0.234                                           # the two ends
HUB = (0.200, 0.214, 0.022)                                      # thrust hub: from, to, radius
MID = (X0 + X1)/2                                                # middle of the length: the tray and the fixture are centred on it
IRON = 7200
PITCH, AX_T, SLOT = 0.064, 0.046, 0.0007                         # tray: distance between shafts, axis height, clearance on each side of a journal
AX_F, CLEAR, CHAM, HUBGAP = 0.095, 0.0005, 0.0015, 0.0010        # fixture: axis height, clearance on each side, lead-in, axial play on each side
