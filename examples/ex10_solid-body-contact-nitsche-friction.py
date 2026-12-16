r"""
Nitsche contact with friction
-----------------------------
A rubber block is pressed on a stiff base and is moved tangentially afterwards. Both
blocks are solid bodies with their own material models and the frictional contact
between them is enforced by Nitsche's method, see
:class:`~felupe_contact.SolidBodyContactNitsche`.

Compared to the penalty friction of Ex. 7, the tangential contact tractions of a Nitsche
contact contain the tangential stress of the rubber block. Hence, the elastic slip of a
sticking contact zone doesn't grow with the tangential contact traction.
"""

# sphinx_gallery_thumbnail_number = -1
import felupe as fem
import numpy as np

from felupe_contact import SolidBodyContactNitsche

# %%
# The base and the rubber block are meshed individually and are combined to a single
# mesh. Each block is a solid body with its own field container, which is linked to the
# global field container. The rubber block is nearly incompressible and the base is a
# thousand times stiffer.
base = fem.Cube(a=(-1, 0, 0), b=(2, 1, 0.5), n=(13, 5, 3))
block = fem.Cube(a=(0.15, 0.15, 0.52), b=(0.85, 0.85, 1.12), n=(6, 6, 5))
container = fem.MeshContainer([base, block], merge=True)
mesh = container.stack()

field = fem.FieldContainer([fem.Field(fem.RegionHexahedron(mesh), dim=3)])
fields = [
    fem.FieldContainer([fem.Field(fem.RegionHexahedron(m), dim=3)])
    for m in container.meshes
]
for f in fields:
    f.link(field)

metal = fem.SolidBody(fem.NeoHooke(mu=1000.0, bulk=5000.0), fields[0])
rubber = fem.SolidBodyNearlyIncompressible(fem.NeoHooke(mu=1.0), fields[1], bulk=100.0)

# %%
# The contact surfaces are created on the outlines of the meshes of both solid bodies.
# The secondary surface is the rubber surface. For large sliding of a soft body on a
# stiff body, the single-pass contact is used. The friction coefficient is
# :math:`\mu = 0.3`.
contact = SolidBodyContactNitsche(rubber, metal, friction=0.3, two_pass=False)

# %%
# The bottom face of the base is fixed. The top face of the rubber block is pressed
# downwards in a first step and it is moved in direction :math:`X` in a second step.
# The pressed boundary keeps its last value in the second step. A job with several solid
# bodies requires the global field container.
top = np.isclose(mesh.z, mesh.z.max())
boundaries = {
    "fixed": fem.Boundary(field[0], fz=0.0),
    "x": fem.Boundary(field[0], mask=top, skip=(0, 1, 1)),
    "y": fem.Boundary(field[0], mask=top, skip=(1, 0, 1)),
    "z": fem.Boundary(field[0], mask=top, skip=(1, 1, 0)),
}
items = [metal, rubber, contact]
press = fem.Step(
    items=items,
    ramp={boundaries["z"]: fem.math.linsteps([0, -0.1], num=2)},
    boundaries=boundaries,
)
move = fem.Step(
    items=items,
    ramp={boundaries["x"]: fem.math.linsteps([0, 0.4], num=8)},
    boundaries=boundaries,
)

# %%
# The transition from sticking to sliding of the whole contact zone (gross sliding) is
# the most demanding part for the Newton-Raphson method. A cutback subdivides the
# substeps which fail to converge.
job = fem.CharacteristicCurve(
    steps=[press, move], boundary=boundaries["x"], plugins=[fem.CutbackPlugin()]
)
job.evaluate(x0=field, verbose=0)

# %%
# The tangential force increases until the whole contact zone slides. Then, it is
# equal to the friction coefficient times the normal force.
fig, ax = job.plot(
    xaxis=0,
    yaxis=0,
    xlabel=r"Displacement $u_X$ $\longrightarrow$",
    ylabel=r"Force $F_X$ $\longrightarrow$",
    marker="o",
)

force = job.y[-1]
print(f"Tangential force / normal force: {-force[0] / force[2]:.3f}")

# %%
# The tangential contact tractions (shear) and the sliding integration points are
# available in the results of the contact. The tangential contact tractions of the
# sliding integration points are located on the Coulomb limit of the contact pressure.
print(contact)

shear = np.linalg.norm(contact.results.shear[0], axis=0)
pressure = contact.results.pressure[0]
print(f"Tangential traction / contact pressure: {np.mean(shear / pressure):.3f}")

# %%
# The penetration is a small fraction of the size of a face.
penetration = -contact.results.gap[0].min()
print(f"Max. penetration / size of a face: {penetration / contact.size:.2e}")

# %%
# The rubber block is sheared by the friction.
rubber.plot("Principal Values of Cauchy Stress").show()
