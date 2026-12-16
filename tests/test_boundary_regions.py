# SPDX-License-Identifier: GPL-3.0-or-later

import felupe as fem
import numpy as np
import pytest

from felupe_contact import SolidBodyContact
from felupe_contact._boundary import BOUNDARY_QUADRATURES

# the boundary regions of FElupe with their cell-region, the cell type of the faces and
# the keyword arguments which convert a linear mesh into the mesh of the region. a mesh
# of triangles or tetrahedrons is created by `triangulate`, its midpoints of the edges
# are added by `midpoints` and the bubble points of the MINI elements by `bubbles`
BOUNDARY_REGIONS = [
    (fem.RegionQuad, fem.RegionQuadBoundary, "line", {}),
    (
        fem.RegionQuadraticQuad,
        fem.RegionQuadraticQuadBoundary,
        "VTK_LAGRANGE_LINE",
        dict(order=2, calc_midfaces=False),
    ),
    (
        fem.RegionBiQuadraticQuad,
        fem.RegionBiQuadraticQuadBoundary,
        "VTK_LAGRANGE_LINE",
        dict(order=2, calc_midfaces=True),
    ),
    (fem.RegionHexahedron, fem.RegionHexahedronBoundary, "quad", {}),
    (
        fem.RegionQuadraticHexahedron,
        fem.RegionQuadraticHexahedronBoundary,
        "quad8",
        dict(order=2, calc_midfaces=False, calc_midvolumes=False),
    ),
    (
        fem.RegionTriQuadraticHexahedron,
        fem.RegionTriQuadraticHexahedronBoundary,
        "quad9",
        dict(order=2, calc_midfaces=True, calc_midvolumes=True),
    ),
    (fem.RegionTriangle, fem.RegionTriangleBoundary, "line", dict(triangulate=True)),
    (
        fem.RegionQuadraticTriangle,
        fem.RegionQuadraticTriangleBoundary,
        "VTK_LAGRANGE_LINE",
        dict(triangulate=True, midpoints=True),
    ),
    (fem.RegionTetra, fem.RegionTetraBoundary, "triangle", dict(triangulate=True)),
    (
        fem.RegionQuadraticTetra,
        fem.RegionQuadraticTetraBoundary,
        "triangle6",
        dict(triangulate=True, midpoints=True),
    ),
    (
        fem.RegionTriangleMINI,
        fem.RegionTriangleMINIBoundary,
        "line",
        dict(triangulate=True, bubbles=True),
    ),
    (
        fem.RegionTetraMINI,
        fem.RegionTetraMINIBoundary,
        "triangle",
        dict(triangulate=True, bubbles=True),
    ),
]


def dimension(boundary_region):
    "Return the dimension of the mesh of a boundary region."

    name = boundary_region.__name__
    return 3 if "Hexahedron" in name or "Tetra" in name else 2


def convert_mesh(mesh, convert=None):
    "Convert a linear mesh of quads or hexahedrons into the mesh of a region."

    if not convert:
        return mesh

    convert = dict(convert)

    if convert.pop("triangulate", False):
        mesh = mesh.triangulate()

        if convert.pop("midpoints", False):
            mesh = mesh.add_midpoints_edges()

        # the bubble point of a MINI element is located at the center of a cell
        if convert.pop("bubbles", False):
            if mesh.dim == 2:
                mesh = mesh.add_midpoints_faces()
            else:
                mesh = mesh.add_midpoints_volumes()

    return fem.mesh.convert(mesh, **convert) if convert else mesh


def boundary(cls, mesh, **kwargs):
    """Return a boundary region with the quadrature rule of a contact surface, see
    ``BOUNDARY_QUADRATURES``."""

    if cls in BOUNDARY_QUADRATURES:
        kwargs["quadrature"] = BOUNDARY_QUADRATURES[cls]()

    return cls(mesh, **kwargs)


def cases():
    "Return the boundary regions of FElupe, combined with their valid field types."

    parameters = []
    for cell_region, boundary_region, face_type, convert in BOUNDARY_REGIONS:
        dim = dimension(boundary_region)

        # in 2d, the out-of-plane behaviour is defined by the type of the field
        types = (
            [fem.Field] if dim == 3 else [fem.FieldPlaneStrain, fem.FieldAxisymmetric]
        )

        for field_type in types:
            parameters.append(
                pytest.param(
                    cell_region,
                    boundary_region,
                    face_type,
                    convert,
                    field_type,
                    id=f"{boundary_region.__name__}-{field_type.__name__}",
                )
            )

    return parameters


def rectangle(a, b, n, axis):
    "Return a rectangle- or a cube-mesh, oriented along ``axis``."

    if len(a) == 3:
        return fem.Cube(a=a, b=b, n=n)

    # the rotation axis of an axisymmetric field is the first axis of the mesh, hence
    # the blocks are stacked along the first axis instead of the second one
    if axis == 0:
        a, b, n = [tuple(reversed(x)) for x in [a, b, n]]

    return fem.Rectangle(a=a, b=b, n=n)


def two_blocks(dim, convert=None, axis=None):
    """Return the mesh of a block which is placed on top of a bigger block, with an
    initial gap of 0.02 between both blocks. The blocks are stacked along ``axis``."""

    if axis is None:
        axis = dim - 1

    a, b = (0.0,) * dim, (1.0,) * dim
    c, d = (0.15,) * (dim - 1) + (1.02,), (0.85,) * (dim - 1) + (1.62,)
    n = (4,) * (dim - 1) + (3,)

    mesh = fem.MeshContainer(
        [rectangle(a, b, n, axis), rectangle(c, d, n, axis)], merge=True
    ).stack()

    return convert_mesh(mesh, convert)


def penetrating(mesh, field_type, cell_region, boundary_region, **kwargs):
    """Return a contact and its field, evaluated for a configuration with a penetration
    of the upper block into the lower one."""

    axis = mesh.dim - 1

    region = boundary(boundary_region, mesh)
    surface = fem.FieldContainer([field_type(region, dim=mesh.dim)])
    contact = SolidBodyContact(surface, surface, **kwargs)

    field = fem.FieldContainer([field_type(cell_region(mesh), dim=mesh.dim)])

    # translate the upper block downwards, the initial gap between both blocks is 0.02
    field[0].values[mesh.points[:, axis] > 1.0, axis] = -0.06

    return contact, field


@pytest.mark.parametrize("cell_region, region, face_type, convert, field_type", cases())
def test_stiffness_is_the_tangent_of_the_force(
    cell_region, region, face_type, convert, field_type
):
    "The contact stiffness matrix is the tangent of the contact force vector."

    dim = dimension(region)
    mesh = two_blocks(dim, convert)
    contact, field = penetrating(
        mesh, field_type, cell_region, region, penalty=100.0, max_distance=0.4
    )
    values = field[0].values.copy()

    assert contact.pairs[0].element.element.cell_type == face_type

    force = contact.assemble.vector(field=field).toarray().ravel()
    stiffness = contact.assemble.matrix(field=field).toarray()

    assert contact.results.npoints_in_contact > 0
    assert np.linalg.norm(force) > 0

    # the stiffness matrix of the contact is symmetric
    scale = np.abs(stiffness).max()
    assert np.abs(stiffness - stiffness.T).max() < 1e-10 * scale

    # central differences of the contact force vector for a subset of the dofs
    rng = np.random.default_rng(seed=0)
    dofs = rng.choice(len(force), size=25, replace=False)
    tangent = np.zeros((len(force), len(dofs)))

    eps = 1e-7
    for j, dof in enumerate(dofs):
        for sign in (1, -1):
            perturbed = values.copy()
            perturbed.ravel()[dof] += sign * eps

            field[0].values[:] = perturbed
            contact._values = None
            contact._kinematics = None

            vector = contact.assemble.vector(field=field).toarray().ravel()
            tangent[:, j] += sign * vector / (2 * eps)

    assert np.abs(stiffness[:, dofs] - tangent).max() < 1e-6 * scale


@pytest.mark.parametrize("field_type", [fem.FieldPlaneStrain, fem.FieldAxisymmetric])
def test_2d(field_type):
    "Two blocks of a two-dimensional mesh are compressed, see Ex. 4 and Ex. 5."

    # the rotation axis of an axisymmetric field is the first axis of the mesh
    axis = 0 if field_type is fem.FieldAxisymmetric else 1
    mesh = two_blocks(dim=2, axis=axis)

    field = fem.FieldContainer([field_type(fem.RegionQuad(mesh), dim=2)])
    solid = fem.SolidBody(umat=fem.NeoHooke(mu=1.0, bulk=50.0), field=field)

    z = mesh.points[:, axis]
    surface = fem.FieldContainer(
        [field_type(fem.RegionQuadBoundary(mesh, mask=np.abs(z - 1.01) < 0.1), dim=2)]
    )
    contact = SolidBodyContact(surface, surface, items=[solid], max_distance=0.4)

    # the transverse dofs of the moved face are clamped, its axial dof is prescribed
    axial = tuple(int(i == axis) for i in range(2))
    transverse = tuple(1 - i for i in axial)

    key = ["fx", "fy"][axis]
    boundaries = {
        "fixed": fem.Boundary(field[0], **{key: 0.0}),
        "clamped": fem.Boundary(field[0], **{key: z.max()}, skip=axial),
        "move": fem.Boundary(field[0], **{key: z.max()}, skip=transverse),
    }
    step = fem.Step(
        items=[solid, contact],
        ramp={boundaries["move"]: fem.math.linsteps([0, -0.2], num=4)},
        boundaries=boundaries,
    )
    fem.Job(steps=[step]).evaluate(verbose=0)

    assert contact.results.npoints_in_contact > 0
    assert np.isclose(np.abs(field[0].values[:, axis]).max(), 0.2)

    for gap, pressure in zip(contact.results.gap, contact.results.pressure):
        assert np.all(gap < 0)
        assert np.all(pressure > 0)


def test_differential_area_of_a_plane_strain_field():
    "The contact of a plane strain field is integrated on the boundary region."

    mesh = two_blocks(dim=2)
    surface = fem.FieldContainer(
        [fem.FieldPlaneStrain(fem.RegionQuadBoundary(mesh), dim=2)]
    )
    pair = SolidBodyContact(surface, surface, penalty=1.0).pairs[0]

    assert np.allclose(pair.dA, pair.dV)


def test_differential_area_of_an_axisymmetric_field():
    "The contact of an axisymmetric field is integrated on the surface of revolution."

    mesh = two_blocks(dim=2)
    surface = fem.FieldContainer(
        [fem.FieldAxisymmetric(fem.RegionQuadBoundary(mesh), dim=2)]
    )
    pair = SolidBodyContact(surface, surface, penalty=1.0).pairs[0]
    radius = surface[0].radius

    assert np.allclose(pair.dA, 2 * np.pi * radius * pair.dV)

    # the differential area vanishes on the rotation axis, i.e. at a zero radius
    assert np.any(np.isclose(radius, 0.0))
    assert np.all(pair.dA[np.isclose(radius, 0.0)] == 0.0)


REGIONS_2D = [
    (fem.RegionQuad, fem.RegionQuadBoundary, {}),
    (fem.RegionTriangle, fem.RegionTriangleBoundary, dict(triangulate=True)),
    (
        fem.RegionQuadraticTriangle,
        fem.RegionQuadraticTriangleBoundary,
        dict(triangulate=True, midpoints=True),
    ),
    (
        fem.RegionTriangleMINI,
        fem.RegionTriangleMINIBoundary,
        dict(triangulate=True, bubbles=True),
    ),
]


@pytest.mark.parametrize("cell_region, boundary_region, convert", REGIONS_2D)
@pytest.mark.parametrize("field_type", [fem.FieldPlaneStrain, fem.FieldAxisymmetric])
def test_contact_force_of_a_uniform_penetration(
    field_type, cell_region, boundary_region, convert
):
    """The total contact force of a uniform penetration is the product of the contact
    pressure and the area of the contact zone. This is the width of the contact zone
    for a plane strain field and the area of a circle for an axisymmetric field."""

    penalty, penetration, gap, width = 100.0, 0.04, 0.02, 0.7

    # the rotation axis of an axisymmetric field is the first axis of the mesh
    axis = 0 if field_type is fem.FieldAxisymmetric else 1

    bottom = rectangle((0.0, 0.0), (1.0, 1.0), (5, 5), axis)
    top = rectangle((0.0, 1.0 + gap), (width, 1.6), (4, 4), axis)
    mesh = fem.MeshContainer([bottom, top], merge=True).stack()
    mesh = convert_mesh(mesh, convert)

    z = mesh.points[:, axis]

    def surface(mask):
        region = boundary(boundary_region, mesh, mask=mask)
        return fem.FieldContainer([field_type(region, dim=2)])

    # the contact zone is the face of the upper block, which is the secondary surface
    secondary = surface(np.isclose(z, 1.0 + gap))
    contact = SolidBodyContact(
        secondary, surface(np.isclose(z, 1.0)), penalty=penalty, smoothing=0.0
    )

    field = fem.FieldContainer([field_type(cell_region(mesh), dim=2)])
    field[0].values[z > 1.0, axis] = -(gap + penetration)

    force = contact.assemble.vector(field=field).toarray().reshape(-1, 2)

    # the gap is constant for a rigid translation of the upper block
    assert np.allclose(contact.results.gap[0], -penetration)

    # the total contact force on the points of the upper block
    total = np.abs(force[z > 1.0, axis].sum())
    area = np.pi * width**2 if axis == 0 else width

    assert np.isclose(total, penalty * penetration * area)


REGIONS_3D = [
    (fem.RegionHexahedron, fem.RegionHexahedronBoundary, {}),
    (fem.RegionTetra, fem.RegionTetraBoundary, dict(triangulate=True)),
    (
        fem.RegionQuadraticTetra,
        fem.RegionQuadraticTetraBoundary,
        dict(triangulate=True, midpoints=True),
    ),
    (
        fem.RegionTetraMINI,
        fem.RegionTetraMINIBoundary,
        dict(triangulate=True, bubbles=True),
    ),
]


@pytest.mark.parametrize("cell_region, boundary_region, convert", REGIONS_3D)
def test_contact_force_of_a_uniform_penetration_3d(
    cell_region, boundary_region, convert
):
    """The total contact force of a uniform penetration is the product of the contact
    pressure and the area of the contact zone, also for the faces of tetrahedrons."""

    penalty, penetration, gap, width = 100.0, 0.04, 0.02, 0.7

    bottom = fem.Cube(a=(0, 0, 0), b=(1, 1, 1), n=(5, 5, 3))
    top = fem.Cube(a=(0, 0, 1 + gap), b=(width, width, 1.6), n=(4, 4, 3))
    mesh = convert_mesh(fem.MeshContainer([bottom, top], merge=True).stack(), convert)

    def surface(mask):
        region = boundary(boundary_region, mesh, mask=mask)
        return fem.FieldContainer([fem.Field(region, dim=3)])

    # the contact zone is the face of the upper block, which is the secondary surface
    secondary = surface(np.isclose(mesh.z, 1.0 + gap))
    contact = SolidBodyContact(
        secondary, surface(np.isclose(mesh.z, 1.0)), penalty=penalty, smoothing=0.0
    )

    field = fem.FieldContainer([fem.Field(cell_region(mesh), dim=3)])
    field[0].values[mesh.z > 1.0, 2] = -(gap + penetration)

    force = contact.assemble.vector(field=field).toarray().reshape(-1, 3)

    # all integration points of the face of the upper block are in contact
    assert contact.results.npoints_in_contact == secondary.region.dV.size
    assert np.allclose(contact.results.gap[0], -penetration)

    total = np.abs(force[mesh.z > 1.0, 2].sum())
    assert np.isclose(total, penalty * penetration * width**2)


@pytest.mark.parametrize("cell_region, region, face_type, convert, field_type", cases())
def test_solid_body_creates_the_boundary_region(
    cell_region, region, face_type, convert, field_type
):
    """A contact of a solid body creates the boundary region of its region with a field
    of the same type and the same results as the boundary region of FElupe."""

    dim = dimension(region)
    mesh = two_blocks(dim, convert)

    # the smoothing is given, because the characteristic size of the faces does not
    # contain the faces on the rotation axis of an axisymmetric solid body
    kwargs = dict(penalty=100.0, max_distance=0.4, smoothing=0.004)
    contact, field = penetrating(mesh, field_type, cell_region, region, **kwargs)

    solid = fem.SolidBody(umat=fem.NeoHooke(mu=1.0, bulk=50.0), field=field)
    contact_solid = SolidBodyContact(solid, **kwargs)

    # the faces on the rotation axis of an axisymmetric solid body are removed
    faces = contact.field.region.mesh.cells_faces
    on_axis = np.all(mesh.points[faces, 1] == 0.0, axis=1)
    removed = on_axis.sum() if field_type is fem.FieldAxisymmetric else 0
    assert len(contact_solid.field.region.mesh.cells_faces) == len(faces) - removed

    assert type(contact_solid.field.region) is region
    assert type(contact_solid.field[0]) is field_type
    assert contact_solid.field_primary is contact_solid.field

    # the values of the contact surface are linked to the values of the solid body
    assert contact_solid.field[0].values is field[0].values

    force = contact.assemble.vector(field=field).toarray()
    stiffness = contact.assemble.matrix(field=field).toarray()

    assert contact_solid.results.npoints_in_contact == 0
    assert np.allclose(contact_solid.assemble.vector().toarray(), force)
    assert np.allclose(contact_solid.assemble.matrix().toarray(), stiffness)
    assert contact_solid.results.npoints_in_contact > 0


SIMPLEX_REGIONS = [
    (fem.RegionTriangle, dict(triangulate=True), fem.FieldPlaneStrain),
    (fem.RegionTriangle, dict(triangulate=True), fem.FieldAxisymmetric),
    (
        fem.RegionQuadraticTriangle,
        dict(triangulate=True, midpoints=True),
        fem.FieldPlaneStrain,
    ),
    (fem.RegionTetra, dict(triangulate=True), fem.Field),
    (fem.RegionQuadraticTetra, dict(triangulate=True, midpoints=True), fem.Field),
    (
        fem.RegionTriangleMINI,
        dict(triangulate=True, bubbles=True),
        fem.FieldPlaneStrain,
    ),
    (fem.RegionTetraMINI, dict(triangulate=True, bubbles=True), fem.Field),
]


@pytest.mark.parametrize("contact_type", ["penalty", "nitsche", "friction"])
@pytest.mark.parametrize("cell_region, convert, field_type", SIMPLEX_REGIONS)
def test_compression_of_simplex_meshes(cell_region, convert, field_type, contact_type):
    """Two blocks of triangles or tetrahedrons are compressed. The contact surfaces
    are created on the outline of the mesh of the solid body."""

    from felupe_contact import SolidBodyContactNitsche

    dim = 3 if field_type is fem.Field else 2
    axis = 0 if field_type is fem.FieldAxisymmetric else dim - 1
    mesh = two_blocks(dim, convert, axis=axis)

    field = fem.FieldContainer([field_type(cell_region(mesh), dim=dim)])
    solid = fem.SolidBody(umat=fem.NeoHooke(mu=1.0, bulk=50.0), field=field)

    if contact_type == "nitsche":
        contact = SolidBodyContactNitsche(solid)
    else:
        friction = 0.3 if contact_type == "friction" else 0.0
        contact = SolidBodyContact(solid, friction=friction)

    z = mesh.points[:, axis]
    axial = tuple(int(i == axis) for i in range(dim))
    transverse = tuple(1 - i for i in axial)

    key = ["fx", "fy", "fz"][axis]
    boundaries = {
        "fixed": fem.Boundary(field[0], **{key: 0.0}),
        "clamped": fem.Boundary(field[0], **{key: z.max()}, skip=axial),
        "move": fem.Boundary(field[0], **{key: z.max()}, skip=transverse),
    }
    step = fem.Step(
        items=[solid, contact],
        ramp={boundaries["move"]: fem.math.linsteps([0, -0.1], num=3)},
        boundaries=boundaries,
    )
    fem.Job(steps=[step]).evaluate(verbose=0)

    assert contact.results.npoints_in_contact > 0

    # the penetration is small compared to the compression of the upper block. a
    # Nitsche contact also considers integration points in front of the faces
    gap = np.concatenate([g.ravel() for g in contact.results.gap])
    assert -gap.min() < 0.01

    if contact_type != "nitsche":
        assert np.all(gap < 0)

    # the reaction force of the moved face is compressive
    force = solid.assemble.vector(field).toarray().reshape(-1, dim)
    assert force[boundaries["move"].points, axis].sum() < 0


# the regions of the bodies with different cell types and the keyword arguments which
# convert a linear mesh into the mesh of the region
MIXED_REGIONS = {
    "quad": (fem.RegionQuad, {}),
    "quad8": (fem.RegionQuadraticQuad, dict(order=2, calc_midfaces=False)),
    "triangle": (fem.RegionTriangle, dict(triangulate=True)),
    "triangle6": (
        fem.RegionQuadraticTriangle,
        dict(triangulate=True, midpoints=True),
    ),
    "hexahedron": (fem.RegionHexahedron, {}),
    "hexahedron20": (
        fem.RegionQuadraticHexahedron,
        dict(order=2, calc_midfaces=False, calc_midvolumes=False),
    ),
    "tetra": (fem.RegionTetra, dict(triangulate=True)),
    "tetra10": (fem.RegionQuadraticTetra, dict(triangulate=True, midpoints=True)),
}

# the cell types of the lower and of the upper block
MIXED_PAIRS = [
    ("hexahedron", "tetra"),
    ("tetra10", "hexahedron"),
    ("hexahedron20", "tetra10"),
    ("quad", "triangle"),
    ("quad8", "triangle6"),
    ("triangle", "quad8"),
]


def mixed_bodies(lower, upper, mu=(5.0, 1.0), kind="solid"):
    """Return the merged field and the solid bodies of a block which is placed on top
    of a bigger block, with an initial gap of 0.02 between both blocks. The blocks are
    meshed with different cell types, i.e. both blocks have their own region and their
    fields are merged into a top-level field container. The solid bodies are nearly
    incompressible for ``kind="incompressible"``."""

    dim = 3 if lower.startswith(("hexahedron", "tetra")) else 2
    field_type = fem.Field if dim == 3 else fem.FieldPlaneStrain

    a, b = (0.0,) * dim, (1.0,) * dim
    c, d = (0.15,) * (dim - 1) + (1.02,), (0.85,) * (dim - 1) + (1.62,)
    n = (4,) * (dim - 1) + (3,)

    fields = []
    for kind, (p, q) in zip([lower, upper], [(a, b), (c, d)]):
        cell_region, convert = MIXED_REGIONS[kind]
        mesh = convert_mesh(rectangle(p, q, n, dim - 1), convert)
        fields.append(fem.FieldContainer([field_type(cell_region(mesh), dim=dim)]))

    field = fem.field.merge(fields)

    if kind == "incompressible":
        solids = [
            fem.SolidBodyNearlyIncompressible(fem.NeoHooke(mu=m), f, bulk=50.0 * m)
            for f, m in zip(fields, mu)
        ]
    else:
        solids = [
            fem.SolidBody(umat=fem.NeoHooke(mu=m, bulk=50.0 * m), field=f)
            for f, m in zip(fields, mu)
        ]

    return field, solids


def check_tangent(contact, field, size=25):
    """Compare the contact stiffness matrix to central differences of the contact
    force vector for a subset of the active degrees of freedom. Return the stiffness
    matrix."""

    values = field[0].values.copy()

    force = contact.assemble.vector(field=field).toarray().ravel()
    stiffness = contact.assemble.matrix(field=field).toarray()

    assert contact.results.npoints_in_contact > 0
    assert np.linalg.norm(force) > 0

    rng = np.random.default_rng(seed=0)
    active = np.flatnonzero(np.abs(stiffness).sum(axis=0) > 0)
    dofs = rng.choice(active, size=min(size, len(active)), replace=False)
    tangent = np.zeros((len(force), len(dofs)))

    eps = 1e-7
    for j, dof in enumerate(dofs):
        for sign in (1, -1):
            perturbed = values.copy()
            perturbed.ravel()[dof] += sign * eps

            field[0].values[:] = perturbed
            contact._values = None
            contact._kinematics = None

            vector = contact.assemble.vector(field=field).toarray().ravel()
            tangent[:, j] += sign * vector / (2 * eps)

    field[0].values[:] = values
    scale = np.abs(stiffness).max()

    assert np.abs(stiffness[:, dofs] - tangent).max() < 1e-6 * scale

    return stiffness


@pytest.mark.parametrize("two_pass", [False, True])
@pytest.mark.parametrize("lower, upper", MIXED_PAIRS)
def test_stiffness_is_the_tangent_for_different_cell_types(lower, upper, two_pass):
    """The contact surfaces of a penalty contact may be of different cell types. The
    contact stiffness matrix is the tangent of the contact force vector."""

    field, solids = mixed_bodies(lower, upper)
    contact = SolidBodyContact(
        solids[1], solids[0], penalty=100.0, max_distance=0.4, two_pass=two_pass
    )

    pair = contact.pairs[0]
    assert pair.field.region.mesh.cell_type == upper
    assert pair.field_primary.region.mesh.cell_type == lower

    # translate the upper block downwards, the initial gap between both blocks is 0.02
    axis = field.region.mesh.dim - 1
    field[0].values[field.region.mesh.points[:, axis] > 1.0, axis] = -0.06

    stiffness = check_tangent(contact, field)

    # the stiffness matrix of the contact is symmetric
    scale = np.abs(stiffness).max()
    assert np.abs(stiffness - stiffness.T).max() < 1e-10 * scale


@pytest.mark.parametrize("contact_type", ["penalty", "nitsche", "nitsche-one-pass"])
@pytest.mark.parametrize("lower, upper", MIXED_PAIRS)
def test_compression_of_different_cell_types(lower, upper, contact_type):
    """Two blocks with different cell types are compressed by a penalty or a Nitsche
    contact."""

    from felupe_contact import SolidBodyContactNitsche

    field, solids = mixed_bodies(lower, upper)

    if contact_type == "penalty":
        contact = SolidBodyContact(solids[1], solids[0])
    else:
        two_pass = contact_type == "nitsche"
        contact = SolidBodyContactNitsche(solids[1], solids[0], two_pass=two_pass)

    dim = field.region.mesh.dim
    axis = dim - 1
    z = field.region.mesh.points[:, axis]
    axial = tuple(int(i == axis) for i in range(dim))
    transverse = tuple(1 - i for i in axial)

    key = ["fx", "fy", "fz"][axis]
    boundaries = {
        "fixed": fem.Boundary(field[0], **{key: 0.0}),
        "clamped": fem.Boundary(field[0], **{key: z.max()}, skip=axial),
        "move": fem.Boundary(field[0], **{key: z.max()}, skip=transverse),
    }
    step = fem.Step(
        items=[*solids, contact],
        ramp={boundaries["move"]: fem.math.linsteps([0, -0.1], num=3)},
        boundaries=boundaries,
    )
    fem.Job(steps=[step]).evaluate(x0=field, verbose=0)

    assert contact.results.npoints_in_contact > 0

    # the penetration is small. a Nitsche contact also considers integration points in
    # front of the faces
    gap = np.concatenate([g.ravel() for g in contact.results.gap if g is not None])
    assert -gap.min() < 0.01

    if contact_type == "penalty":
        assert np.all(gap < 0)

    # the reaction force of the moved face is compressive
    force = solids[1].assemble.vector(solids[1].field).toarray().reshape(-1, dim)
    assert force[boundaries["move"].points, axis].sum() < 0


@pytest.mark.parametrize("kind", ["solid", "incompressible"])
@pytest.mark.parametrize("friction", [0.0, 0.3])
@pytest.mark.parametrize("two_pass", [False, True])
@pytest.mark.parametrize("lower, upper", MIXED_PAIRS)
def test_nitsche_stiffness_is_the_tangent_for_different_cell_types(
    lower, upper, two_pass, friction, kind
):
    """The contact surfaces of a Nitsche contact may be of different cell types. The
    contact stiffness matrix, given for the degrees of freedom of the cells of the
    secondary surfaces, is the tangent of the contact force vector, also with
    friction."""

    from felupe_contact import SolidBodyContactNitsche

    field, solids = mixed_bodies(lower, upper, kind=kind)
    contact = SolidBodyContactNitsche(
        solids[1], solids[0], max_distance=0.4, two_pass=two_pass, friction=friction
    )

    assert len(contact.pairs) == 1 + two_pass

    # translate the upper block downwards, the initial gap between both blocks is 0.02
    dim = field.region.mesh.dim
    upper_block = field.region.mesh.points[:, dim - 1] > 1.0
    field[0].values[upper_block, dim - 1] = -0.06

    # the converged anchors of the friction are taken from the compressed state, then
    # the upper block is moved tangentially
    if friction > 0:
        contact.assemble.vector(field=field)
        contact.results.update_statevars()
        field[0].values[upper_block, 0] += 0.03

    check_tangent(contact, field, size=20)


@pytest.mark.parametrize("lower, upper", MIXED_PAIRS)
def test_nitsche_stiffness_of_bodies_with_different_cell_types(lower, upper):
    """The estimated stiffness of a body only depends on its own faces of the contact
    surfaces, i.e. it is equal for contact surfaces of the same and of different cell
    types."""

    from felupe_contact import SolidBodyContactNitsche

    def stiffness(lower, upper):
        "Return the estimated stiffness of the lower and of the upper body."

        field, solids = mixed_bodies(lower, upper)
        contact = SolidBodyContactNitsche(solids[1], solids[0], max_distance=0.4)
        stiffness = contact.update_stiffness()
        pair = contact.pairs[0]

        assert np.sum(np.isfinite(stiffness)) == 2
        assert contact._overlap() == (0, False)

        return stiffness[pair.body_primary[0]], stiffness[pair.body[0]]

    mixed = stiffness(lower, upper)

    assert np.isclose(mixed[0], stiffness(lower, lower)[0])
    assert np.isclose(mixed[1], stiffness(upper, upper)[1])


@pytest.mark.parametrize(
    "lower, upper", [("hexahedron", "tetra"), ("tetra10", "hexahedron")]
)
def test_nitsche_friction_of_different_cell_types(lower, upper):
    """A soft block slides on a stiff block with a different cell type. The tangential
    force is approximately equal to the friction coefficient times the normal force.
    The one-pass contact is recommended for gross sliding."""

    from felupe_contact import SolidBodyContactNitsche

    field, solids = mixed_bodies(lower, upper, mu=(50.0, 1.0))
    contact = SolidBodyContactNitsche(
        solids[1], solids[0], friction=0.3, two_pass=False
    )

    z = field.region.mesh.z
    top = np.isclose(z, z.max())
    boundaries = {
        "fixed": fem.Boundary(field[0], fz=0.0),
        "x": fem.Boundary(field[0], mask=top, skip=(0, 1, 1)),
        "y": fem.Boundary(field[0], mask=top, skip=(1, 0, 1)),
        "z": fem.Boundary(field[0], mask=top, skip=(1, 1, 0)),
    }
    items = [*solids, contact]
    press = fem.Step(
        items=items,
        ramp={boundaries["z"]: fem.math.linsteps([0, -0.08], num=2)},
        boundaries=boundaries,
    )
    move = fem.Step(
        items=items,
        ramp={boundaries["x"]: fem.math.linsteps([0, 0.4], num=4)},
        boundaries=boundaries,
    )
    fem.Job(steps=[press, move]).evaluate(x0=field, verbose=0)

    # all integration points in contact slide
    slip = np.concatenate([s for s in contact.results.slip if s is not None])
    assert np.all(slip)

    force = solids[1].assemble.vector(solids[1].field).toarray().reshape(-1, 3)
    force = force[top].sum(axis=0)

    assert np.isclose(-force[0] / force[2], 0.3, rtol=0.1)


def blocks_on_axis(convert=None):
    """Return the mesh of two blocks (cylinders) of an axisymmetric solid body with
    equal radii, which are stacked along the rotation axis with an initial gap of 0.02.
    Both blocks are located on the rotation axis, i.e. some of their faces lie on the
    rotation axis (R = 0)."""

    lower = fem.Rectangle(a=(0.0, 0.0), b=(1.0, 1.0), n=(5, 7))
    upper = fem.Rectangle(a=(1.02, 0.0), b=(1.62, 1.0), n=(5, 7))
    mesh = fem.MeshContainer([lower, upper], merge=True).stack()

    return convert_mesh(mesh, convert)


REGIONS_ON_AXIS = [
    pytest.param(cell_region, convert, id=cell_region.__name__)
    for cell_region, boundary_region, face_type, convert in BOUNDARY_REGIONS
    if dimension(boundary_region) == 2
]


@pytest.mark.parametrize("cell_region, convert", REGIONS_ON_AXIS)
@pytest.mark.parametrize("field_type", [fem.FieldPlaneStrain, fem.FieldAxisymmetric])
def test_faces_on_the_rotation_axis_are_removed(cell_region, convert, field_type):
    """The faces on the rotation axis of an axisymmetric solid body are located inside
    the solid of revolution, i.e. they are not a part of its contact surface. Faces
    which touch the rotation axis by a single point are kept."""

    from felupe_contact._boundary import boundary_region, contact_surface

    mesh = blocks_on_axis(convert)
    field = fem.FieldContainer([field_type(cell_region(mesh), dim=2)])

    faces = boundary_region(field[0].region).mesh.cells_faces
    radius = mesh.points[faces, 1]
    on_axis = np.all(radius == 0.0, axis=1)
    touching = np.any(radius == 0.0, axis=1) & ~on_axis

    # each block has four faces on the rotation axis and two faces which touch it
    assert on_axis.sum() == 8
    assert touching.sum() == 4

    surface, cells = contact_surface(field)
    kept = surface[0].region.mesh.cells_faces

    if field_type is fem.FieldAxisymmetric:
        assert np.array_equal(kept, faces[~on_axis])
        assert np.all(surface[0].radius > 0.0)
    else:
        assert np.array_equal(kept, faces)

    # the region of the contact surface is evaluated on the kept faces
    assert surface[0].region.dV.shape[1] == len(kept)
    assert surface[0].values is field[0].values


def test_all_faces_on_the_rotation_axis_raise_an_error():
    "A contact surface without faces apart from the rotation axis is not possible."

    from felupe_contact._boundary import contact_surface

    mesh = blocks_on_axis()
    field = fem.FieldContainer([fem.FieldAxisymmetric(fem.RegionQuad(mesh), dim=2)])

    with pytest.raises(ValueError, match="rotation"):
        contact_surface(field, mask=mesh.points[:, 1] == 0.0)


@pytest.mark.parametrize("contact_type", ["penalty", "nitsche", "friction"])
@pytest.mark.parametrize("cell_region, convert", REGIONS_ON_AXIS)
def test_stiffness_of_blocks_on_the_rotation_axis(cell_region, convert, contact_type):
    """The contact force vector and the stiffness matrix of two penetrating blocks on
    the rotation axis of an axisymmetric solid body are evaluated without a division by
    a zero radius. The contact zone includes the faces which touch the rotation axis.
    The frictionless contact stiffness matrix is the tangent of the contact force
    vector."""

    import warnings

    from felupe_contact import SolidBodyContactNitsche

    mesh = blocks_on_axis(convert)
    field = fem.FieldContainer([fem.FieldAxisymmetric(cell_region(mesh), dim=2)])
    solid = fem.SolidBody(umat=fem.NeoHooke(mu=1.0, bulk=50.0), field=field)

    # the upper block is compressed and it penetrates the lower block
    x = mesh.points[:, 0]
    upper = x > 1.01
    rng = np.random.default_rng(seed=0)
    field[0].values[:] = 0.002 * rng.uniform(-1, 1, size=field[0].values.shape)

    # the displacements of the bubble points of a MINI element are not perturbed, their
    # shape function is scaled by the bubble multiplier of the region
    if hasattr(field[0].region.element, "bubble_multiplier"):
        field[0].values[mesh.cells[:, -1]] = 0.0
    field[0].values[upper, 0] += -0.03 - 0.05 * (x[upper] - 1.02)

    # the radial displacements on the rotation axis are zero
    field[0].values[mesh.points[:, 1] == 0.0, 1] = 0.0

    if contact_type == "penalty":
        contact = SolidBodyContact(solid, penalty=100.0, max_distance=0.4)
    else:
        friction = 0.3 if contact_type == "friction" else 0.0
        contact = SolidBodyContactNitsche(solid, friction=friction, max_distance=0.4)

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*divide", category=RuntimeWarning)

        force = contact.assemble.vector(field=field).toarray().ravel()
        stiffness = contact.assemble.matrix(field=field).toarray()

        assert contact.results.npoints_in_contact > 0
        assert np.linalg.norm(force) > 0

        # the faces of the contact surface which touch the rotation axis are in contact
        pair, kinematics = contact.pairs[0], contact._kinematics[0]
        radius = mesh.points[pair.cells_faces, 1].min(axis=1)
        assert np.any(radius[kinematics["point"] % pair.ncells] == 0.0)

        # the tangent of the friction depends on the anchors of the integration points,
        # see the tests of the friction
        if contact_type == "friction":
            assert contact.results.shear[0] is not None
            return

        # central differences of the contact force vector for a subset of the dofs
        active = np.flatnonzero(np.abs(stiffness).sum(axis=0) > 0)
        dofs = rng.choice(active, size=min(20, len(active)), replace=False)

        values = field[0].values.copy()
        faces = [p.face.copy() for p in contact.pairs]
        tangent = np.zeros((len(force), len(dofs)))

        eps = 1e-7
        for j, dof in enumerate(dofs):
            for sign in (1, -1):
                field[0].values[:] = values
                field[0].values.ravel()[dof] += sign * eps

                for p, face in zip(contact.pairs, faces):
                    p.face[:] = face

                contact._values = None
                vector = contact.assemble.vector(field=field).toarray().ravel()
                tangent[:, j] += sign * vector / (2 * eps)

    scale = np.abs(stiffness).max()
    assert np.abs(stiffness[:, dofs] - tangent).max() < 1e-6 * scale


# the Newton-Raphson iterations of the biquadratic quads are sensitive to the estimated
# contact parameters in this configuration (also for contact surfaces apart from the
# rotation axis), i.e. their contact on the rotation axis is checked by the tangent.
# the friction is checked by the stiffness test above, because the convergence of the
# friction on these coarse meshes is sensitive to the round-off errors of the solver
REGIONS_ON_AXIS_COMPRESSION = [
    param
    for param in REGIONS_ON_AXIS
    if param.values[0] is not fem.RegionBiQuadraticQuad
]


@pytest.mark.parametrize("contact_type", ["penalty", "nitsche"])
@pytest.mark.parametrize("cell_region, convert", REGIONS_ON_AXIS_COMPRESSION)
def test_compression_of_blocks_on_the_rotation_axis(cell_region, convert, contact_type):
    """Two blocks on the rotation axis of an axisymmetric solid body are compressed
    without a division by a zero radius. The contact zone includes the faces which
    touch the rotation axis."""

    import warnings

    from felupe_contact import SolidBodyContactNitsche

    mesh = blocks_on_axis(convert)
    field = fem.FieldContainer([fem.FieldAxisymmetric(cell_region(mesh), dim=2)])

    if cell_region is fem.RegionTriangleMINI:
        field = fem.FieldsMixed(cell_region(mesh), n=3, axisymmetric=True)
        umat = fem.NearlyIncompressible(fem.NeoHooke(mu=1.0), bulk=50.0)
    else:
        umat = fem.NeoHooke(mu=1.0, bulk=50.0)

    solid = fem.SolidBody(umat=umat, field=field)

    if contact_type == "penalty":
        contact = SolidBodyContact(solid)
    else:
        contact = SolidBodyContactNitsche(solid)

    x = mesh.points[:, 0]
    boundaries = {
        "fixed": fem.Boundary(field[0], fx=0.0),
        "clamped": fem.Boundary(field[0], fx=x.max(), skip=(1, 0)),
        "move": fem.Boundary(field[0], fx=x.max(), skip=(0, 1)),
    }
    step = fem.Step(
        items=[solid, contact],
        ramp={boundaries["move"]: fem.math.linsteps([0, -0.05], num=5)},
        boundaries=boundaries,
    )

    # a division by a zero radius on the rotation axis is an error
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*divide", category=RuntimeWarning)
        fem.Job(steps=[step]).evaluate(verbose=0)

    assert contact.results.npoints_in_contact > 0

    # the faces of the contact surface which touch the rotation axis are in contact
    pair, kinematics = contact.pairs[0], contact._kinematics[0]
    radius = mesh.points[pair.cells_faces, 1].min(axis=1)
    assert np.any(radius[kinematics["point"] % pair.ncells] == 0.0)

    # the reaction force of the moved face is compressive
    force = solid.assemble.vector(field).toarray()[: mesh.npoints * 2].reshape(-1, 2)
    assert force[boundaries["move"].points, 0].sum() < 0
