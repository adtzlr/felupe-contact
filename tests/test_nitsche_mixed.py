"Tests of the Nitsche contact of solid bodies with mixed fields."

import felupe as fem
import numpy as np
import pytest
from felupe.tools._newton import fun_items, jac_items
from scipy.sparse import csr_matrix

from felupe_contact import SolidBodyContactNitsche


def blocks(dim):
    "Return the mesh of a block which is placed on top of a bigger block."

    if dim == 3:
        lower = fem.Cube(a=(0, 0, 0), b=(1, 1, 1), n=3)
        upper = fem.Cube(a=(0.15, 0.15, 1.02), b=(0.85, 0.85, 1.62), n=3)
    else:
        lower = fem.Rectangle(a=(0, 0), b=(1, 1), n=3)
        upper = fem.Rectangle(a=(0.15, 1.02), b=(0.85, 1.62), n=3)

    return fem.MeshContainer([lower, upper], merge=True).stack()


# the regions of the displacement field of mixed fields, i.e. the combinations of the
# shape functions of the displacements and of the dual fields (pressure and volume
# ratio) of FElupe
REGIONS = {
    "Q1/P0-hexahedron": lambda m: fem.RegionHexahedron(m),
    "Q2/P0-hexahedron20": lambda m: fem.RegionQuadraticHexahedron(
        m.add_midpoints_edges()
    ),
    "Q2/Q1-hexahedron27": lambda m: fem.RegionTriQuadraticHexahedron(
        m.add_midpoints_edges().add_midpoints_faces().add_midpoints_volumes()
    ),
    "P2/P1-tetra10": lambda m: fem.RegionQuadraticTetra(
        m.triangulate().add_midpoints_edges()
    ),
    "P1+/P1-tetra-mini": lambda m: fem.RegionTetraMINI(
        m.triangulate().add_midpoints_volumes()
    ),
    "Q1/P0-quad": lambda m: fem.RegionQuad(m),
    "Q2/P0-quad8": lambda m: fem.RegionQuadraticQuad(m.add_midpoints_edges()),
    "Q2/Q1-quad9": lambda m: fem.RegionBiQuadraticQuad(
        m.add_midpoints_edges().add_midpoints_faces()
    ),
    "P2/P1-triangle6": lambda m: fem.RegionQuadraticTriangle(
        m.triangulate().add_midpoints_edges()
    ),
    "P1+/P1-triangle-mini": lambda m: fem.RegionTriangleMINI(
        m.triangulate().add_midpoints_faces()
    ),
}


def mixed(kind, umat="nearly-incompressible", axisymmetric=False, **kwargs):
    """Return the mixed fields, the solid body and the Nitsche contact of two stacked
    blocks on a single mesh."""

    mesh = blocks(3 if "tetra" in kind or "hexa" in kind else 2)

    # the radius of an axisymmetric field is the second coordinate, i.e. the mesh is
    # moved away from the rotation axis
    if axisymmetric:
        mesh.points[:, 1] += 0.5

    region = REGIONS[kind](mesh)
    dim = region.mesh.dim

    options = {}
    if dim == 2:
        options = {"axisymmetric": True} if axisymmetric else {"planestrain": True}

    field = fem.FieldsMixed(region, n=3, **options)

    if umat == "nearly-incompressible":
        material = fem.NearlyIncompressible(fem.NeoHooke(mu=1.0), bulk=50.0)
    else:
        material = fem.ThreeFieldVariation(fem.NeoHooke(mu=1.0, bulk=50.0))

    solid = fem.SolidBody(material, field)
    contact = SolidBodyContactNitsche(solid, **{"max_distance": 0.4, **kwargs})

    return field, solid, contact


def compress(field, contact, friction=False):
    """Translate the upper block downwards, set non-trivial values of the dual fields
    and, for friction, move the upper block tangentially w.r.t. the converged
    anchors."""

    dim = field.region.mesh.dim
    z = field.region.mesh.points[:, dim - 1]
    upper = z > z.min() + 1.01
    field[0].values[upper, dim - 1] = -0.05

    rng = np.random.default_rng(seed=1)
    for dual in field.fields[1:]:
        dual.values += 0.05 * rng.random(dual.values.shape)

    if friction:
        fun_items([contact], field)
        contact.results.update_statevars()
        field[0].values[upper, 0] += 0.02


def check_tangent(items, x, size=20):
    """Compare the global stiffness matrix of the items to central differences of the
    global force vector for a subset of the active degrees of freedom of the
    displacements and of the dual fields. Return the relative change of the force
    vector w.r.t. the dual fields."""

    stiffness = jac_items(items, x).toarray()
    scale = np.abs(stiffness).max()

    offsets = np.concatenate([[0], np.cumsum(x.fieldsizes)])
    active = np.flatnonzero(np.abs(stiffness).sum(axis=0) > 0)
    displacements, duals = active[active < offsets[1]], active[active >= offsets[1]]

    rng = np.random.default_rng(seed=0)
    dofs = np.concatenate(
        [
            rng.choice(displacements, min(size, len(displacements)), replace=False),
            rng.choice(duals, min(size, len(duals)), replace=False),
        ]
    )

    values = [f.values.copy() for f in x.fields]
    tangent = np.zeros((len(stiffness), len(dofs)))

    eps = 1e-7
    for j, dof in enumerate(dofs):
        k = np.searchsorted(offsets, dof, side="right") - 1

        for sign in (1, -1):
            for field, value in zip(x.fields, values):
                field.values[:] = value

            x.fields[k].values.ravel()[dof - offsets[k]] += sign * eps

            for item in items:
                item._values = None

            tangent[:, j] += sign * fun_items(items, x) / (2 * eps)

    for field, value in zip(x.fields, values):
        field.values[:] = value

    assert np.abs(stiffness[:, dofs] - tangent).max() < 1e-6 * scale

    return np.abs(stiffness[:, offsets[1] :]).max() / scale


@pytest.mark.parametrize("friction", [0.0, 0.3])
@pytest.mark.parametrize("kind", REGIONS.keys())
def test_stiffness_is_the_tangent_for_mixed_fields(kind, friction):
    """The contact tractions depend on the dual fields of a mixed-field formulation.
    The contact stiffness matrix is the tangent of the contact force vector w.r.t. the
    displacements and the dual fields, also with friction."""

    field, solid, contact = mixed(kind, friction=friction)
    compress(field, contact, friction=friction > 0)

    # the dual fields are added to the field container of the contact
    assert len(contact.field.fields) == 3
    assert contact.field.fields[1] is field[1]
    assert contact.field.slots is None

    assert check_tangent([contact], field) > 0
    assert contact.results.npoints_in_contact > 0

    size = sum(field.fieldsizes)
    assert contact.assemble.matrix().shape == (size, size)

    # the matrix is resized on demand
    resize = csr_matrix((size + 3, size + 3))
    assert contact.assemble.matrix(resize=resize).shape == resize.shape


@pytest.mark.parametrize("axisymmetric", [False, True])
@pytest.mark.parametrize("umat", ["nearly-incompressible", "three-field-variation"])
def test_stiffness_is_the_tangent_for_materials_on_mixed_fields(umat, axisymmetric):
    """The stiffness matrix is the tangent of the force vector for the material models
    on mixed fields of FElupe, also for axisymmetric fields."""

    field, solid, contact = mixed("Q1/P0-quad", umat, axisymmetric=axisymmetric)
    compress(field, contact)

    assert check_tangent([contact], field) > 0


@pytest.mark.parametrize("kind", REGIONS.keys())
def test_interpolation_of_the_dual_fields(kind):
    """The dual fields are interpolated exactly at the integration points of the faces,
    i.e. a constant dual field is equal to the value of the cell and a linear dual
    field is equal to the linear function of the coordinates of the integration
    points."""

    field, solid, contact = mixed(kind)
    surface = contact.surfaces[0]

    points = field.region.mesh.points
    cells = field.region.mesh.cells
    dual = field[1]
    npoints = dual.region.mesh.cells.shape[1]

    def linear(x):
        return 1.0 + x @ np.arange(2, 2 + x.shape[-1])

    if npoints == 1:
        values = np.arange(len(cells), dtype=float)
        dual.values[dual.region.mesh.cells[:, 0], 0] = values
        expected = np.broadcast_to(
            values[surface.cell], (surface.h.shape[1], len(surface.cell))
        )
    else:
        # the dual cells are given on the corner points of the cells
        dual.values[dual.region.mesh.cells.ravel(), 0] = linear(
            points[cells[:, :npoints]]
        ).ravel()

        region = contact.pairs[0].field.region
        x = np.einsum("aq,cak->qck", region.h[..., 0], points[region.mesh.cells])
        expected = linear(x)

    assert np.allclose(surface.interpolate()[0][0], expected)


@pytest.mark.parametrize("kind", REGIONS.keys())
def test_job_with_mixed_fields(kind):
    "A Nitsche contact of a solid body with mixed fields converges in a job."

    field, solid, contact = mixed(kind, max_distance=None)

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
        items=[solid, contact],
        ramp={boundaries["move"]: fem.math.linsteps([0, -0.1], num=3)},
        boundaries=boundaries,
    )
    job = fem.Job(steps=[step]).evaluate(verbose=0)

    assert all([len(norms) <= 10 for norms in job.fnorms])
    assert contact.results.npoints_in_contact > 0

    gap = np.concatenate([g for g in contact.results.gap if g is not None])
    assert -gap.min() < 0.01


def merged(lower="mixed", upper="mixed"):
    """Return the top-level field container, the field containers and the solid bodies
    of a block of hexahedrons and a block of quadratic tetrahedrons on top of it. The
    blocks have mixed fields or a displacement field and their field containers are
    merged by :func:`felupe.field.merge`."""

    meshes = [
        fem.Cube(a=(0, 0, 0), b=(1, 1, 1), n=3),
        fem.Cube(a=(0.15, 0.15, 1.02), b=(0.85, 0.85, 1.62), n=3),
    ]
    regions = [
        fem.RegionHexahedron(meshes[0]),
        fem.RegionQuadraticTetra(meshes[1].triangulate().add_midpoints_edges()),
    ]

    fields = [
        fem.FieldsMixed(region, n=3)
        if kind == "mixed"
        else fem.FieldContainer([fem.Field(region, dim=3)])
        for region, kind in zip(regions, [lower, upper])
    ]
    x0 = fem.field.merge(fields)

    solids = []
    for field, kind, mu in zip(fields, [lower, upper], [5.0, 1.0]):
        if kind == "mixed":
            umat = fem.NearlyIncompressible(fem.NeoHooke(mu=mu), bulk=50.0 * mu)
        else:
            umat = fem.NeoHooke(mu=mu, bulk=50.0 * mu)

        solids.append(fem.SolidBody(umat, field))

    return x0, fields, solids


@pytest.mark.parametrize("two_pass", [False, True])
@pytest.mark.parametrize(
    "lower, upper", [("mixed", "mixed"), ("mixed", "solid"), ("solid", "mixed")]
)
def test_stiffness_is_the_tangent_for_merged_mixed_fields(lower, upper, two_pass):
    """The dual fields of solid bodies with mixed fields, which are merged into a
    top-level field container, are mapped to their slots in the top-level field
    container. The global stiffness matrix is the tangent of the global force
    vector."""

    x0, fields, solids = merged(lower, upper)
    contact = SolidBodyContactNitsche(
        solids[1], solids[0], max_distance=0.4, two_pass=two_pass, friction=0.3
    )

    # the dual fields of the secondary and of the primary body
    slots = {"mixed": {"mixed": [0, 3, 4, 1, 2], "solid": [0, 1, 2]}}
    slots["solid"] = {"mixed": [0, 1, 2]}
    assert contact.field.slots == slots[lower][upper]

    compress(x0, contact, friction=True)
    coupling = check_tangent([contact], x0)

    # the stress of a secondary surface with a displacement field doesn't depend on the
    # dual fields of the primary body (one-pass contact)
    if upper == "solid" and not two_pass:
        assert coupling == 0
    else:
        assert coupling > 0


def test_job_with_merged_mixed_fields():
    """A block of quadratic tetrahedrons with mixed fields is pressed on a block of
    hexahedrons with mixed fields, their field containers are merged."""

    x0, fields, solids = merged()
    contact = SolidBodyContactNitsche(solids[1], solids[0])

    z = x0.region.mesh.z
    boundaries = {
        "fixed": fem.Boundary(x0[0], fz=0.0),
        "clamped": fem.Boundary(x0[0], fz=z.max(), skip=(0, 0, 1)),
        "move": fem.Boundary(x0[0], fz=z.max(), skip=(1, 1, 0)),
    }
    step = fem.Step(
        items=[*solids, contact],
        ramp={boundaries["move"]: fem.math.linsteps([0, -0.1], num=3)},
        boundaries=boundaries,
    )
    job = fem.Job(steps=[step]).evaluate(x0=x0, verbose=0)

    assert all([len(norms) <= 8 for norms in job.fnorms])

    gap = np.concatenate([g for g in contact.results.gap if g is not None])
    assert -gap.min() < 0.01


def test_mixed_fields_of_different_field_containers():
    """Solid bodies with mixed fields on different field containers require merged
    field containers, otherwise the slots of the dual fields are unknown."""

    mesh = blocks(3)
    umat = fem.NearlyIncompressible(fem.NeoHooke(mu=1.0), bulk=50.0)
    solids = [
        fem.SolidBody(umat, fem.FieldsMixed(fem.RegionHexahedron(mesh), n=3))
        for _ in range(2)
    ]

    with pytest.raises(NotImplementedError, match="merged"):
        SolidBodyContactNitsche(*solids)
