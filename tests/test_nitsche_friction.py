# SPDX-License-Identifier: GPL-3.0-or-later

import felupe as fem
import numpy as np
import pytest

from felupe_contact import SolidBodyContact, SolidBodyContactNitsche

# the boundary regions of FElupe with their cell-region and the keyword arguments which
# convert a linear mesh into the mesh of the region
BOUNDARY_REGIONS = [
    (fem.RegionQuad, {}),
    (fem.RegionQuadraticQuad, dict(order=2, calc_midfaces=False)),
    (fem.RegionBiQuadraticQuad, dict(order=2, calc_midfaces=True)),
    (fem.RegionHexahedron, {}),
    (
        fem.RegionQuadraticHexahedron,
        dict(order=2, calc_midfaces=False, calc_midvolumes=False),
    ),
    (
        fem.RegionTriQuadraticHexahedron,
        dict(order=2, calc_midfaces=True, calc_midvolumes=True),
    ),
]

HEXAHEDRON = BOUNDARY_REGIONS[3]
QUAD = BOUNDARY_REGIONS[0]


def cases():
    "Return the regions of FElupe, combined with their valid field types."

    parameters = []
    for cell_region, convert in BOUNDARY_REGIONS:
        dim = 3 if "Hexahedron" in cell_region.__name__ else 2
        types = (
            [fem.Field] if dim == 3 else [fem.FieldPlaneStrain, fem.FieldAxisymmetric]
        )

        for field_type in types:
            parameters.append(
                pytest.param(
                    (cell_region, convert),
                    field_type,
                    id=f"{cell_region.__name__}-{field_type.__name__}",
                )
            )

    return parameters


def two_blocks(dim, convert=None, top=1.02):
    """Return the mesh of a block which is placed on top of a bigger block and the mask
    of the points of the upper block."""

    a, b = (0.0,) * dim, (1.0,) * dim
    c, d = (0.15,) * (dim - 1) + (top,), (0.85,) * (dim - 1) + (top + 0.6,)
    n = (4,) * (dim - 1) + (3,)

    blocks = [fem.Rectangle, fem.Cube][dim - 2]
    lower, upper = blocks(a, b, n=n), blocks(c, d, n=n)
    mesh = fem.MeshContainer([lower, upper], merge=True).stack()

    if convert:
        mesh = fem.mesh.convert(mesh, **convert)

    mask = np.zeros(mesh.npoints, dtype=bool)
    mask[np.unique(mesh.cells[lower.ncells :])] = True

    return mesh, mask


def solid_body(mesh, field_type=fem.Field, region=fem.RegionHexahedron, kind="solid"):
    "Return the field and a solid body of a mesh."

    dim = mesh.dim

    # the rotation axis of an axisymmetric field is the first axis of the mesh
    if field_type is fem.FieldAxisymmetric:
        mesh = mesh.copy()
        mesh.points[:, 1] += 0.5

    field = fem.FieldContainer([field_type(region(mesh), dim=dim)])

    if kind == "solid":
        solid = fem.SolidBody(umat=fem.NeoHooke(mu=1.0, bulk=5.0), field=field)

    elif kind == "incompressible":
        solid = fem.SolidBodyNearlyIncompressible(
            umat=fem.NeoHooke(mu=1.0), field=field, bulk=20.0
        )

    else:
        umat = fem.Hyperelastic(
            fem.finite_strain_viscoelastic, mu=1.0, eta=1.0, dtime=1.0, nstatevars=6
        )
        solid = fem.SolidBodyNearlyIncompressible(umat=umat, field=field, bulk=20.0)

    return field, solid


def frictional(regions, field_type, kind="solid", top=1.02, **kwargs):
    """Return a frictional Nitsche contact on all faces of two blocks, its field and
    the mask of the points of the upper block."""

    cell_region, convert = regions
    dim = 2 if field_type in (fem.FieldPlaneStrain, fem.FieldAxisymmetric) else 3
    mesh, upper = two_blocks(dim, convert, top=top)

    field, solid = solid_body(mesh, field_type, cell_region, kind=kind)
    kwargs = {"max_distance": 0.4, "friction": 0.3, **kwargs}
    contact = SolidBodyContactNitsche(solid, **kwargs)

    return contact, field, upper


def configure(contact, field, upper, case, seed=0):
    """Accept a converged (penetrating) configuration of two blocks and move the upper
    block tangentially. The tangential displacement leads to sticking (``"stick"``) or
    sliding (``"slide"``) integration points or the integration points slide over the
    edges of the faces of the primary surface (``"transfer"``). For ``"new"``, the
    converged configuration is not accepted, i.e. all integration points come into
    contact within the increment."""

    rng = np.random.default_rng(seed)
    values = field[0].values
    dim = values.shape[1]

    # the converged configuration with a penetration and with distorted faces
    values[upper, dim - 1] = -0.06
    values[~upper] += 0.003 * rng.standard_normal(values[~upper].shape)

    if case != "new":
        contact.assemble.vector(field=field)
        contact.results.update_statevars()

    shift = {"stick": 1e-4, "slide": 0.05, "transfer": 0.15, "new": 0.05}[case]
    values[upper, : dim - 1] += shift * np.linspace(1.0, 0.5, dim - 1)
    values[upper, dim - 1] -= 0.01
    values += 1e-4 * rng.standard_normal(values.shape)


def central_differences(contact, field, dofs, eps=1e-7):
    """Return the central differences of the contact force vector w.r.t. the given
    degrees of freedom, evaluated for fixed faces and fixed state variables."""

    values = field[0].values.copy()
    faces = [pair.face.copy() for pair in contact.pairs]
    columns = []

    for dof in dofs:
        column = 0.0
        for sign in (1, -1):
            field[0].values[:] = values
            field[0].values.ravel()[dof] += sign * eps

            for pair, face in zip(contact.pairs, faces):
                pair.face[:] = face

            contact._values = None
            vector = contact.assemble.vector(field=field).toarray().ravel()
            column = column + sign * vector / (2 * eps)

        columns.append(column)

    field[0].values[:] = values
    for pair, face in zip(contact.pairs, faces):
        pair.face[:] = face

    contact._values = None

    return np.stack(columns, axis=1)


def check_tangent(contact, field, ndofs=24):
    "Check that the stiffness matrix is the tangent of the contact force vector."

    force = contact.assemble.vector(field=field).toarray().ravel()
    stiffness = contact.assemble.matrix(field=field).toarray()

    assert contact.results.npoints_in_contact > 0
    assert np.linalg.norm(force) > 0

    rng = np.random.default_rng(seed=0)
    active = np.flatnonzero(np.abs(stiffness).sum(axis=0) > 0)
    dofs = rng.choice(active, size=min(ndofs, len(active)), replace=False)

    tangent = central_differences(contact, field, dofs)
    scale = np.abs(stiffness).max()

    assert np.abs(stiffness[:, dofs] - tangent).max() < 1e-6 * scale

    return stiffness


def slides(contact):
    "Return the mask of the sliding integration points of all surface pairs."

    return np.concatenate([s for s in contact.results.slip if s is not None])


def concatenate(results, axis=-1):
    "Concatenate the results of all surface pairs with integration points in contact."

    return np.concatenate([r for r in results if r is not None], axis=axis)


@pytest.mark.parametrize("regions, field_type", cases())
@pytest.mark.parametrize("kind", ["solid", "incompressible"])
@pytest.mark.parametrize("case", ["stick", "slide"])
def test_stiffness_is_the_tangent_of_the_force(regions, field_type, kind, case):
    """The stiffness matrix of the frictional Nitsche contact is the tangent of the
    force vector, including the change of the tangential traction of the solid body."""

    contact, field, upper = frictional(regions, field_type, kind=kind)
    configure(contact, field, upper, case)
    check_tangent(contact, field)

    assert np.all(slides(contact) == (case == "slide"))

    # the friction contributes to the force vector
    reference, field_ref, upper = frictional(
        regions, field_type, kind=kind, friction=0.0
    )
    reference.assemble.vector(field=field)

    force = contact.assemble.vector(field=field).toarray()
    assert not np.allclose(reference.assemble.vector(field=field).toarray(), force)


@pytest.mark.parametrize("case", ["stick", "slide", "transfer", "new"])
@pytest.mark.parametrize("friction", [0.3, np.inf])
@pytest.mark.parametrize("kind", ["solid", "incompressible", "viscoelastic"])
def test_stiffness_is_the_tangent_for_all_cases(case, friction, kind):
    """The stiffness matrix is the tangent of the force vector for anchors on other
    faces, for new integration points, for a rough contact and for a material model
    with state variables."""

    contact, field, upper = frictional(
        HEXAHEDRON, fem.Field, kind=kind, friction=friction
    )
    configure(contact, field, upper, case)
    check_tangent(contact, field)

    if np.isinf(friction) or case == "stick":
        assert not np.any(slides(contact))
    else:
        assert np.all(slides(contact))

    statevars = contact.results.statevars
    for kin, anchors in zip(contact._kinematics, statevars["face"]):
        anchor = anchors[kin["point"]]

        if case == "new":
            assert np.all(anchor < 0)

        if case == "transfer":
            assert np.any((anchor >= 0) & (anchor != kin["face"]))


def test_new_integration_points_at_a_positive_gap():
    """A new integration point at a positive gap is in contact if the normal stress of
    the solid body is compressive, but it has not touched the primary surface yet,
    i.e. its fraction of the increment after the first contact is zero."""

    contact, field, upper = frictional(HEXAHEDRON, fem.Field)
    configure(contact, field, upper, "new")
    contact.assemble.vector(field=field)

    pair, kin = contact.pairs[0], dict(contact._kinematics[0])
    statevars = {
        "points": contact.results.statevars["points"],
        "face": contact.results.statevars["face"][0],
        "coordinates": contact.results.statevars["coordinates"][0],
    }

    # the converged gap of the undeformed configuration is positive
    kin["gap"] = np.linspace(-1e-2, 2e-2, len(kin["gap"]))
    scale, dscale = pair.anchors(kin, statevars)[2:]
    ahead = kin["gap"] >= 0

    assert np.all(scale[ahead] == 0) and np.all(dscale[ahead] == 0)
    assert np.all((scale[~ahead] > 0) & (scale[~ahead] < 1))

    # a gap which is equal to the converged gap is not singular
    kin["gap"][:] = 0.02
    scale, dscale = pair.anchors(kin, statevars)[2:]

    assert np.all(np.isfinite(scale)) and np.all(scale == 0)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("case", ["stick", "slide"])
def test_stiffness_is_the_tangent_for_simplices(dim, case):
    "The stiffness matrix is the tangent of the force vector for triangles and tetras."

    mesh, upper = two_blocks(dim)
    mesh = mesh.triangulate()
    region, field_type = [
        (fem.RegionTriangle, fem.FieldPlaneStrain),
        (fem.RegionTetra, fem.Field),
    ][dim - 2]

    field, solid = solid_body(mesh, field_type, region, kind="incompressible")
    contact = SolidBodyContactNitsche(solid, max_distance=0.4, friction=0.3)

    configure(contact, field, upper, case)
    check_tangent(contact, field)


def test_geometric_stiffness():
    "The geometric part of the stiffness matrix of the friction may be deactivated."

    matrices = []
    for geometric_stiffness in [True, False]:
        contact, field, upper = frictional(
            HEXAHEDRON, fem.Field, geometric_stiffness=geometric_stiffness
        )
        configure(contact, field, upper, "slide")
        matrices.append(contact.assemble.matrix(field=field).toarray())

    assert not np.allclose(*matrices)


def test_variation_of_the_traction_vector():
    """The change of the normal component of the traction vector is the projection of
    the change of the traction vector on the normal vector."""

    for field_type, regions in [(fem.Field, HEXAHEDRON), (fem.FieldAxisymmetric, QUAD)]:
        contact, field, upper = frictional(regions, field_type, kind="incompressible")
        configure(contact, field, upper, "slide")
        contact.assemble.vector(field=field)

        surface, kin, traction = contact.surfaces[0], contact._kinematics[0], None
        traction = contact._traction[0]
        statevars = contact.results.statevars["material"][0]

        normal = surface.variation(kin, traction, statevars)
        vector = surface.variation(kin, traction, statevars, vector=True)

        assert vector.shape == (kin["normal"].shape[0], *normal.shape)
        assert np.allclose(np.einsum("ip,ivp->vp", kin["normal"], vector), normal)


def stacked_blocks(dim, kind="solid", gap=0.0, **kwargs):
    """Return a frictional Nitsche contact of two stacked blocks with matching meshes,
    the field and the solid body."""

    if dim == 3:
        blocks, region, field_type = fem.Cube, fem.RegionHexahedron, fem.Field
    else:
        blocks, region, field_type = fem.Rectangle, fem.RegionQuad, fem.FieldPlaneStrain

    lower = blocks(a=(0,) * dim, b=(1,) * dim, n=3)
    upper = blocks(a=(0,) * (dim - 1) + (1 + gap,), b=(1,) * (dim - 1) + (2,), n=3)
    mesh = fem.MeshContainer([lower, upper], merge=False).stack()

    field, solid = solid_body(mesh, field_type, region, kind=kind)
    contact = SolidBodyContactNitsche(solid, max_distance=0.4, **kwargs)

    return contact, field, solid


def patch_test(cls, dim=3, kind="solid", **kwargs):
    """Apply a homogeneous deformation (compression and shear) on two stacked blocks
    with matching meshes. All points are prescribed except the points of the contact
    surfaces which are located inside the faces of the interface. Return the contact,
    the field and the homogeneous displacements."""

    if cls is SolidBodyContactNitsche:
        contact, field, solid = stacked_blocks(dim, kind=kind, **kwargs)
    else:
        contact, field, solid = stacked_blocks(dim, kind=kind, friction=0.0)
        contact = cls(solid, max_distance=0.4, **kwargs)

    mesh = field.region.mesh

    F = np.eye(dim)
    F[dim - 1, dim - 1] = 0.9
    F[0, dim - 1] = 0.1

    X = mesh.points
    u = X @ (F - np.eye(dim)).T

    interface = np.isclose(X[:, dim - 1], 1.0)
    inside = np.all((X[:, : dim - 1] > 0) & (X[:, : dim - 1] < 1), axis=1)
    prescribed = ~(interface & inside)

    boundaries = {"prescribed": fem.Boundary(field[0], mask=prescribed)}
    ramp = {boundaries["prescribed"]: [s * u[prescribed].ravel() for s in [0.5, 1.0]]}
    step = fem.Step(items=[solid, contact], ramp=ramp, boundaries=boundaries)
    fem.Job(steps=[step]).evaluate(verbose=0)

    return contact, field, u


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("kind", ["solid", "incompressible"])
def test_patch_test(dim, kind):
    """The homogeneous deformation is the solution of a sticking frictional Nitsche
    contact, i.e. the gap and the elastic slip are zero and the tangential contact
    tractions are equal to the homogeneous shear stress, independent of the Nitsche
    parameters. A penalty contact does not pass the patch test."""

    parameters = [
        {"penalty_scale": 0.5},
        {"penalty_scale": 10.0},
        {"penalty_scale": 10.0, "penalty_tangential": 1.0},
    ]

    for kwargs in parameters:
        contact, field, u = patch_test(
            SolidBodyContactNitsche,
            dim=dim,
            kind=kind,
            smoothing=0.0,
            friction=0.5,
            **kwargs,
        )

        shear = concatenate(contact.results.shear)
        pressure = concatenate(contact.results.pressure)
        gap = concatenate(contact.results.gap)

        assert not np.any(slides(contact))
        assert np.abs(field[0].values - u).max() < 1e-8
        assert np.abs(gap).max() < 1e-8

        # the tangential tractions of the homogeneous stress state, which act in
        # opposite directions on both sides of the interface
        magnitude = np.linalg.norm(shear, axis=0)
        assert np.allclose(magnitude, magnitude[0])
        assert np.allclose(np.abs(shear[0]), magnitude)
        assert np.allclose(pressure, pressure[0])
        assert magnitude[0] > 0.01 * pressure[0]

    contact, field, u = patch_test(
        SolidBodyContact, dim=dim, kind=kind, smoothing=0.0, friction=np.inf
    )
    assert np.abs(field[0].values - u).max() > 1e-3


def test_patch_test_sliding():
    """The tangential contact tractions of sliding integration points are located on
    the Coulomb limit."""

    contact, field, u = patch_test(SolidBodyContactNitsche, friction=0.05)

    shear = concatenate(contact.results.shear)
    pressure = concatenate(contact.results.pressure)

    assert np.all(slides(contact))
    assert np.allclose(np.linalg.norm(shear, axis=0), 0.05 * pressure)


def test_relocated_anchors_reproduce_the_force():
    """The anchors of sliding integration points are relocated, i.e. the force vector
    is reproduced for the next increment with unchanged displacements, although the
    tangential traction of the solid body is contained in the trial traction."""

    contact, field, upper = frictional(HEXAHEDRON, fem.Field, kind="incompressible")
    configure(contact, field, upper, "slide")

    force = contact.assemble.vector(field=field).toarray()
    assert np.all(slides(contact))

    contact.results.update_statevars()
    assert np.allclose(contact.assemble.vector(field=field).toarray(), force)

    # an integration point, which is located on the limit, sticks
    assert not np.any(slides(contact))


def stiff_base(n=(7, 3, 2), **kwargs):
    """Return a frictional Nitsche contact of a rubber block on a stiff base, the solid
    bodies, the global field and the boundary conditions."""

    base = fem.Cube(a=(-1, 0, 0), b=(2, 1, 0.5), n=n)
    block = fem.Cube(a=(0.15, 0.15, 0.52), b=(0.85, 0.85, 1.12), n=(4, 4, 3))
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
    rubber = fem.SolidBodyNearlyIncompressible(fem.NeoHooke(mu=1.0), fields[1], 100.0)
    kwargs = {"friction": 0.3, "two_pass": False, **kwargs}
    contact = SolidBodyContactNitsche(rubber, metal, **kwargs)

    top = np.isclose(mesh.z, mesh.z.max())
    boundaries = {
        "fixed": fem.Boundary(field[0], fz=0.0),
        "x": fem.Boundary(field[0], mask=top, skip=(0, 1, 1)),
        "y": fem.Boundary(field[0], mask=top, skip=(1, 0, 1)),
        "z": fem.Boundary(field[0], mask=top, skip=(1, 1, 0)),
    }

    return contact, [metal, rubber], field, boundaries


def solve(slide=0.3, num=6, plugins=None, **kwargs):
    """Press a rubber block on a stiff base and move it tangentially. Return the
    contact, the forces of the moved boundary and the field."""

    contact, solids, field, boundaries = stiff_base(**kwargs)
    items = [*solids, contact]

    press = fem.Step(
        items=items,
        ramp={boundaries["z"]: fem.math.linsteps([0, -0.1], num=2)},
        boundaries=boundaries,
    )
    move = fem.Step(
        items=items,
        ramp={boundaries["x"]: fem.math.linsteps([0, slide], num=num)},
        boundaries=boundaries,
    )
    job = fem.CharacteristicCurve(
        steps=[press, move], boundary=boundaries["x"], plugins=plugins or []
    )
    job.evaluate(x0=field, verbose=0)

    return contact, np.array(job.y), field


def test_gross_sliding_on_a_stiff_base():
    """The tangential force of a rubber block, which slides on a stiff base, is equal
    to the friction coefficient times the normal force. The penetration is small."""

    contact, forces, field = solve(plugins=[fem.CutbackPlugin()])

    assert np.all(slides(contact))
    assert np.isclose(forces[-1, 0] / forces[-1, 2], -0.3, rtol=1e-2)

    # the tangential tractions are located on the Coulomb limit
    shear = concatenate(contact.results.shear)
    pressure = concatenate(contact.results.pressure)
    assert np.allclose(np.linalg.norm(shear, axis=0), 0.3 * pressure)

    gap = concatenate(contact.results.gap)
    assert -gap.min() < 1e-2 * contact.size


def test_tangential_nitsche_parameter_in_gross_sliding():
    """A smaller tangential Nitsche parameter doesn't change the tangential force of
    gross sliding, but it improves the convergence of the transition from sticking to
    sliding."""

    contact, solids, field, boundaries = stiff_base()
    contact.assemble.vector(field=field)
    penalty_tangential = 0.1 * contact.penalty

    with pytest.raises(fem.NewtonConvergenceError):
        solve(num=12)

    contact, forces, field = solve(num=12, penalty_tangential=penalty_tangential)
    reference = solve(plugins=[fem.CutbackPlugin()])[1]

    assert np.all(slides(contact))
    assert np.allclose(forces[-1], reference[-1], rtol=1e-3)


def test_partial_slip():
    "A small tangential movement leads to sticking and sliding integration points."

    contact, forces, field = solve(slide=0.04, num=2)
    slip = slides(contact)

    assert np.any(slip) and not np.all(slip)
    assert abs(forces[-1, 0]) < 0.3 * abs(forces[-1, 2])


def test_two_pass():
    """Each surface pair of a weighted two-pass contact has its own anchors and the
    tangential tractions are weighted like the contact pressures."""

    contact, forces, field = solve(slide=0.04, num=2, two_pass=True)

    statevars = contact.results.statevars
    assert len(contact.pairs) == 2
    assert len(statevars["face"]) == len(statevars["coordinates"]) == 2
    assert all(np.any(face >= 0) for face in statevars["face"])

    contact.assemble.vector(field=field)
    pair, kin, fr = contact.pairs[0], contact._kinematics[0], contact._friction[0]
    weight = contact._weights[0]

    assert np.all(weight < 1)
    assert np.allclose(
        weight * pair.vector_friction(kin, fr),
        pair.vector_friction(kin, {**fr, "traction": weight * fr["traction"]}),
    )


def test_state_variables_of_the_converged_increment():
    """The state variables are the deformed coordinates, the state variables of the
    material models and the anchors of the last converged increment."""

    contact, forces, field = solve(slide=0.04, num=2)

    statevars = contact.results.statevars
    x = contact.field.region.mesh.points + field[0].values

    assert set(statevars.keys()) == {"points", "material", "face", "coordinates"}
    assert np.allclose(statevars["points"], x)

    # all integration points in contact (and only those) are anchored
    kin = contact._kinematics[0]
    anchored = np.flatnonzero(statevars["face"][0] >= 0)

    assert np.array_equal(anchored, kin["point"])
    assert np.array_equal(statevars["face"][0][anchored], kin["face"])


def test_checkpoint_and_restore():
    "The state variables of the friction are restored from a checkpoint."

    contact, forces, field = solve(slide=0.04, num=2)
    checkpoint = contact.checkpoint()
    force = contact.assemble.vector(field=field).toarray()

    field[0].values[:, 0] += 0.05
    contact.assemble.vector(field=field)
    contact.results.update_statevars()
    field[0].values[:, 0] -= 0.05

    contact.restore(checkpoint)

    statevars = contact.results.statevars
    assert np.array_equal(statevars["face"][0], checkpoint["statevars"]["face"][0])
    assert np.allclose(contact.assemble.vector(field=field).toarray(), force)


class RejectOnce(fem.Plugin):
    """Reject the first converged solution of the tangential movement, i.e. after the
    state variables are updated."""

    def __init__(self):
        self.steps = 0
        self.substeps = 0

    def before_step(self, context, state):
        self.steps += 1

    def after_newton(self, context, state):
        if self.steps == 2:
            self.substeps += 1

            if self.substeps == 2:
                raise fem.NewtonConvergenceError("The converged solution is rejected.")


def test_cutback_is_equal_to_smaller_increments():
    """A cutback of the tangential movement gives the same (path-dependent) result as
    smaller increments, i.e. the state variables are restored from the checkpoint."""

    cutback = fem.CutbackPlugin()
    field = solve(slide=0.04, num=1, plugins=[RejectOnce(), cutback])[2]
    reference = solve(slide=0.04, num=2)[2]

    assert cutback.load_factors[-1] == [0.5, 1.0]
    assert np.allclose(field[0].values, reference[0].values)


def test_frictionless_contact():
    "A frictionless Nitsche contact has no anchors and no tangential tractions."

    contact, field, upper = frictional(HEXAHEDRON, fem.Field, friction=0.0)
    configure(contact, field, upper, "slide")
    contact.assemble.vector(field=field)

    assert "face" not in contact.results.statevars
    assert all(s is None for s in contact.results.shear)
    assert all(s is None for s in contact.results.slip)


def test_tangential_penalty():
    """The tangential Nitsche parameter is equal to the Nitsche parameter by default,
    otherwise it is given by ``penalty_tangential``."""

    contact, field, upper = frictional(HEXAHEDRON, fem.Field, penalty=7.0)
    stiffness, dstiffness = contact.tangential_penalty(np.ones(3), np.ones(3))

    assert contact.elastic_slip is None
    assert np.allclose(stiffness, 7.0) and np.allclose(dstiffness, 0.0)

    contact, field, upper = frictional(
        HEXAHEDRON, fem.Field, penalty=7.0, penalty_tangential=2.0
    )
    stiffness, dstiffness = contact.tangential_penalty(np.ones(3), np.ones(3))

    assert np.allclose(stiffness, 2.0) and np.allclose(dstiffness, 0.0)

    # the tangent is consistent for a given tangential Nitsche parameter
    configure(contact, field, upper, "slide")
    check_tangent(contact, field)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"friction": -0.1}, "friction coefficient"),
        ({"penalty_tangential": 0.0}, "tangential penalty"),
    ],
)
def test_invalid_parameters(kwargs, match):
    "The friction coefficient and the tangential Nitsche parameter are validated."

    with pytest.raises(ValueError, match=match):
        frictional(HEXAHEDRON, fem.Field, **kwargs)


def test_repr():
    "The representation shows the friction coefficient and the sliding points."

    contact, forces, field = solve(slide=0.04, num=2)
    nslip = int(slides(contact).sum())

    assert "Friction coefficient: 0.3" in repr(contact)
    assert f"Integration points sliding: {nslip}" in repr(contact)
