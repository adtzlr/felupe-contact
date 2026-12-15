r"""
Solid-body contact (tetrahedrons)
---------------------------------
A rubber block is pressed on a (stiffer) block. Both blocks are meshed
individually and are combined to a single mesh.

Compared to Ex. 1, a mesh with quadratic tetrahedrons is used, i.e. the faces of the
contact surfaces are quadratic triangles instead of quads.
"""

# sphinx_gallery_thumbnail_number = -1
import felupe as fem

from felupe_contact import SolidBodyContact

# %%
# The hexahedrons of both blocks are split into tetrahedrons and the midpoints of the
# edges are added, i.e. the cells are quadratic tetrahedrons.
bottom = fem.Cube(a=(0, 0, 0), b=(1, 1, 1), n=(5, 5, 4))
top = fem.Cube(a=(0.15, 0.15, 1.02), b=(0.85, 0.85, 1.62), n=(4, 4, 4))
container = fem.MeshContainer([bottom, top], merge=True)
mesh = container.stack().triangulate().add_midpoints_edges()

region = fem.RegionQuadraticTetra(mesh)
field = fem.FieldContainer([fem.Field(region, dim=3)])
solid = fem.SolidBody(umat=fem.NeoHooke(mu=1.0, bulk=50.0), field=field)

# %%
# The contact surfaces are created on the outline of the mesh of the solid body, i.e.
# on a :class:`~felupe.RegionQuadraticTetraBoundary`. Its faces are quadratic triangles
# with seven integration points per face.
contact = SolidBodyContact(solid)

# %%
# The bottom face of the lower block is fixed and the top face of the upper block is
# moved downwards. Quadratic tetrahedrons require smaller load increments than
# hexahedrons for this large compression, already without a contact.
boundaries = {
    "fixed": fem.Boundary(field[0], fz=0.0),
    "clamped": fem.Boundary(field[0], fz=mesh.z.max(), skip=(0, 0, 1)),
    "move": fem.Boundary(field[0], fz=mesh.z.max(), skip=(1, 1, 0)),
}
move = fem.math.linsteps([0, -0.3], num=10)
step = fem.Step(
    items=[solid, contact],
    ramp={boundaries["move"]: move},
    boundaries=boundaries,
)
job = fem.Job(steps=[step]).evaluate(verbose=0)

# %%
# The number of integration points which are in contact and the penalty stiffness,
# which is estimated from the given items, are available in the contact object.
print(contact)

# %%
# The principal values of the Cauchy stress are available in the solid body
# and can be plotted.
solid.plot("Principal Values of Cauchy Stress").show()
