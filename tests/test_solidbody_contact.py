# SPDX-License-Identifier: GPL-3.0-or-later

import warnings

import felupe as fem
import numpy as np
import pytest
from scipy.sparse import csr_matrix

from felupe_contact import SolidBodyContact, SolidBodyContactNitsche
from felupe_contact._solidbody_contact import ContactSurfacePair, condensed_diagonal


def two_blocks():
    "Return the mesh of a block which is placed on top of a bigger block."

    bottom = fem.Cube(a=(0, 0, 0), b=(1, 1, 1), n=(4, 4, 3))
    top = fem.Cube(a=(0.15, 0.15, 1.02), b=(0.85, 0.85, 1.62), n=(3, 3, 3))

    return fem.MeshContainer([bottom, top], merge=True).stack()


def solid_body(mesh):
    "Return the field and the solid body of a mesh."

    field = fem.FieldContainer([fem.Field(fem.RegionHexahedron(mesh), dim=3)])
    solid = fem.SolidBody(umat=fem.NeoHooke(mu=1.0, bulk=50.0), field=field)

    return field, solid


def surface(mesh, mask=None):
    "Return a field container on a boundary region of a mesh."

    region = fem.RegionHexahedronBoundary(mesh, mask=mask)

    return fem.FieldContainer([fem.Field(region, dim=3)])


def surfaces(mesh, masked):
    "Return the secondary and the primary contact surface of the two blocks."

    if not masked:
        return surface(mesh), surface(mesh)

    # only the faces in the region of interest, i.e. near the contact zone
    return (
        surface(mesh, mask=np.logical_and(mesh.z > 1.0, mesh.z < 1.1)),
        surface(mesh, mask=np.isclose(mesh.z, 1.0)),
    )


def compress(mesh, field, solid, contact, move=-0.3, num=3, plugins=None):
    "Move the top face of the upper block downwards and return the solved job."

    boundaries = {
        "fixed": fem.Boundary(field[0], fz=0.0),
        "clamped": fem.Boundary(field[0], fz=mesh.z.max(), skip=(0, 0, 1)),
        "move": fem.Boundary(field[0], fz=mesh.z.max(), skip=(1, 1, 0)),
    }
    step = fem.Step(
        items=[solid, contact],
        ramp={boundaries["move"]: fem.math.linsteps([0, move], num=num)},
        boundaries=boundaries,
    )

    return fem.Job(steps=[step], plugins=plugins or []).evaluate(verbose=0)


def solve(masked, move=-0.3, num=3, plugins=None, **kwargs):
    "Compress the two blocks and return the contact and the displacements."

    mesh = two_blocks()
    field, solid = solid_body(mesh)
    secondary, primary = surfaces(mesh, masked=masked)

    contact = SolidBodyContact(secondary, primary, items=[solid], **kwargs)
    compress(mesh, field, solid, contact, move=move, num=num, plugins=plugins)

    return contact, field[0].values


def test_masked_surfaces():
    "The faces in the region of interest are used as contact surfaces, see Ex. 1."

    contact, displacement = solve(masked=True)

    assert contact.results.npoints_in_contact == 16
    assert np.isclose(np.abs(displacement).max(), 0.3)


def test_all_faces():
    "All faces on the outline of the mesh are used as contact surfaces, see Ex. 2."

    contact, displacement = solve(masked=False)

    # both faces of the contact zone are secondary surfaces, hence the number of
    # integration points in contact is twice the number of Ex. 1
    assert contact.results.npoints_in_contact == 32
    assert np.isclose(np.abs(displacement).max(), 0.3)


def test_all_faces_agrees_with_masked_surfaces():
    "Both choices of the contact surfaces give the same displacement field."

    displacement_masked = solve(masked=True)[1]
    displacement_all = solve(masked=False)[1]

    assert np.abs(displacement_masked - displacement_all).max() < 5e-3


def test_gap_is_negative():
    "The gap is negative for all integration points which are in contact."

    contact = solve(masked=False)[0]

    for gap in contact.results.gap:
        assert gap is None or np.all(gap < 0)


def test_pressure_is_positive():
    "The contact pressure is positive for all integration points in contact."

    contact = solve(masked=False)[0]

    for pressure in contact.results.pressure:
        assert pressure is None or np.all(pressure > 0)


@pytest.mark.parametrize("masked", [True, False])
def test_two_pass(masked):
    "A two-pass contact evaluates both surface pairs with half of the potential."

    contact = solve(masked=masked, num=1, two_pass=True)[0]

    assert len(contact.pairs) == 2
    assert contact.pairs[0].weight == 0.5
    assert contact.results.npoints_in_contact > 0


def test_without_geometric_stiffness():
    "The contact converges without the geometric part of the stiffness matrix."

    contact = solve(masked=False, num=1, geometric_stiffness=False)[0]

    assert contact.results.npoints_in_contact == 32


def test_without_smoothing():
    "The contact converges with a non-regularized penalty law."

    contact = solve(masked=False, num=1, smoothing=0.0)[0]

    assert contact.smoothing == 0.0
    assert contact.results.npoints_in_contact == 32


def test_parallel():
    "The contact is assembled with a threaded assembly."

    mesh = two_blocks()
    field, solid = solid_body(mesh)
    secondary, primary = surfaces(mesh, masked=False)
    contact = SolidBodyContact(secondary, primary, items=[solid], penalty=500.0)

    force = contact.assemble.vector(parallel=True)
    stiffness = contact.assemble.matrix(parallel=True)

    assert force.shape == (field[0].indices.dof.size, 1)
    assert stiffness.shape[0] == force.shape[0]


def test_given_penalty():
    "A given penalty stiffness is used instead of the estimated one."

    mesh = two_blocks()
    secondary, primary = surfaces(mesh, masked=False)
    contact = SolidBodyContact(secondary, primary, penalty=1234.0)

    assert contact.penalty == 1234.0


def test_estimated_penalty():
    "The penalty stiffness is estimated from the stiffness of the given items."

    mesh = two_blocks()
    field, solid = solid_body(mesh)
    secondary, primary = surfaces(mesh, masked=False)
    contact = SolidBodyContact(secondary, primary, items=[solid])

    assert contact.penalty is None
    assert contact.update_penalty() > 0
    assert contact.penalty > 0


def test_estimated_penalty_from_assembled_stiffness():
    "The already assembled stiffness matrix of an item is re-used."

    mesh = two_blocks()
    field, solid = solid_body(mesh)
    secondary, primary = surfaces(mesh, masked=False)

    solid.assemble.matrix()
    contact = SolidBodyContact(secondary, primary, items=[solid])

    assert solid.results.stiffness is not None
    assert contact.update_penalty() > 0


def test_default_smoothing_and_max_distance():
    "The smoothing length and the search distance are derived from the face size."

    mesh = two_blocks()
    secondary, primary = surfaces(mesh, masked=False)
    contact = SolidBodyContact(secondary, primary, penalty=1.0)

    assert contact.smoothing == 1e-2 * contact.size
    assert contact.max_distance == contact.size


def test_default_max_distance_for_thin_bodies():
    """A rubber pad is pressed on a thin steel plate (plane strain). The free outer face
    of the pad and the back face of the plate are opposed. A maximum distance of more
    than their distance detects them as a deeply penetrated face-pair and the
    Newton-Raphson method does not converge. The default, the size of a face, is
    smaller than the thickness of both bodies."""

    plate = fem.Rectangle(a=(0, 0), b=(0.3, 2), n=(2, 11))
    pad = fem.Rectangle(a=(0.32, 0.4), b=(0.62, 1.6), n=(3, 7))
    fp = fem.FieldContainer([fem.FieldPlaneStrain(fem.RegionQuad(plate), dim=2)])
    fr = fem.FieldContainer([fem.FieldPlaneStrain(fem.RegionQuad(pad), dim=2)])
    field = fem.field.merge([fp, fr])
    steel = fem.SolidBody(fem.LinearElasticLargeStrain(E=1e3, nu=0.3), fp)
    rubber = fem.SolidBody(fem.NeoHooke(mu=1, bulk=50), fr)
    contact = SolidBodyContact(rubber, steel)

    x = field.mesh_container.points[:, 0]
    boundaries = {
        "fixed": fem.Boundary(field[0], mask=np.isclose(x, 0)),
        "clamped": fem.Boundary(field[0], mask=np.isclose(x, 0.62), skip=(1, 0)),
        "move": fem.Boundary(field[0], mask=np.isclose(x, 0.62), skip=(0, 1)),
    }
    step = fem.Step(
        items=[steel, rubber, contact],
        ramp={boundaries["move"]: fem.math.linsteps([0, -0.15], num=8)},
        boundaries=boundaries,
    )
    fem.Job(steps=[step]).evaluate(x0=field, tol=1e-2, verbose=0)

    gap = np.concatenate(contact.results.gap)
    assert contact.results.npoints_in_contact == 12
    assert -0.1 * contact.size < gap.min() < 0

    # five face sizes (the former default) exceed the distance of the outer face of the
    # pad and the back face of the plate, i.e. these faces are detected as a contact
    pair = contact.pairs[0]
    kinematics = pair.kinematics(
        x=field.region.mesh.points + field[0].values,
        max_distance=5 * contact.size,
        candidates=contact.candidates,
        tolerance=contact.tolerance,
        facing=contact.facing,
        self_contact=False,
    )
    pair.face[:] = -1

    assert kinematics["gap"].min() < -2 * contact.size


def test_repr():
    "The representation contains the penalty stiffness and the contact state."

    mesh = two_blocks()
    secondary, primary = surfaces(mesh, masked=False)
    contact = SolidBodyContact(secondary, primary, penalty=100.0)

    assert "SolidBodyContact" in repr(contact)
    assert "100.0" in repr(contact)


def test_pressure_law():
    "The regularized penalty law is continuous at the end of the transition zone."

    mesh = two_blocks()
    secondary, primary = surfaces(mesh, masked=False)
    contact = SolidBodyContact(secondary, primary, penalty=100.0, smoothing=0.1)

    gap = np.array([0.5, 0.0, -0.05, -0.1, -0.5])
    pressure, dpressure = contact.pressure(gap)

    # open, transition (quadratic) and closed (linear) states of the contact
    assert np.allclose(pressure, [0.0, 0.0, 1.25, 5.0, 45.0])
    assert np.allclose(dpressure, [0.0, 0.0, -50.0, -100.0, -100.0])


def test_pressure_law_without_smoothing():
    "The non-regularized penalty law is linear for a closed contact."

    mesh = two_blocks()
    secondary, primary = surfaces(mesh, masked=False)
    contact = SolidBodyContact(secondary, primary, penalty=100.0, smoothing=0.0)

    pressure, dpressure = contact.pressure(np.array([0.5, -0.5]))

    assert np.allclose(pressure, [0.0, 50.0])
    assert np.allclose(dpressure, [0.0, -100.0])


def test_kinematics_are_cached():
    "The contact kinematics are only evaluated once per displacement field."

    mesh = two_blocks()
    field, solid = solid_body(mesh)
    secondary, primary = surfaces(mesh, masked=False)
    contact = SolidBodyContact(secondary, primary, items=[solid])

    kinematics = contact._extract()

    assert contact._extract() is kinematics


def test_normals_point_outwards():
    "The unit normal vectors of the faces of the bottom face of a block point down."

    mesh = fem.Cube(a=(0, 0, 0), b=(1, 1, 1), n=(3, 3, 3))
    secondary = surface(mesh)
    contact = SolidBodyContact(
        secondary, surface(mesh), penalty=1.0, self_contact=True, max_distance=0.5
    )

    pair = contact.pairs[0]

    # the unit normal vectors are given in the array-layout of FElupe, i.e. with the
    # components on the leading and the faces on the trailing axis
    normals = pair.normals(mesh.points)
    center = mesh.points[pair.cells_faces].mean(axis=1)

    assert np.allclose(fem.math.norm(normals, axis=0), 1.0)
    assert np.allclose(normals[:, np.isclose(center[:, 2], 0.0)].T, [0.0, 0.0, -1.0])
    assert np.allclose(normals[:, np.isclose(center[:, 2], 1.0)].T, [0.0, 0.0, 1.0])


def test_separated_bodies_are_not_in_contact():
    "Two bodies which are far apart from each other are not in contact."

    bottom = fem.Cube(a=(0, 0, 0), b=(1, 1, 1), n=(3, 3, 3))
    top = fem.Cube(a=(0.2, 0.2, 3.0), b=(0.8, 0.8, 3.6), n=(3, 3, 3))
    mesh = fem.MeshContainer([bottom, top], merge=True).stack()

    field, solid = solid_body(mesh)
    contact = SolidBodyContact(surface(mesh), surface(mesh), items=[solid])

    force = contact.assemble.vector()
    stiffness = contact.assemble.matrix()

    assert contact.results.npoints_in_contact == 0
    assert force.nnz == 0
    assert stiffness.nnz == 0


def test_resize_of_vector_and_matrix():
    "The assembled contact vector and matrix are resized on demand."

    mesh = two_blocks()
    field, solid = solid_body(mesh)
    contact = SolidBodyContact(surface(mesh), surface(mesh), items=[solid])

    ndof = field[0].indices.dof.size
    force = contact.assemble.vector(resize=csr_matrix((ndof + 3, 1)))
    stiffness = contact.assemble.matrix(resize=csr_matrix((ndof + 3, ndof + 3)))

    assert force.shape == (ndof + 3, 1)
    assert stiffness.shape == (ndof + 3, ndof + 3)


def test_requires_items_or_penalty():
    "Either the items or the penalty stiffness must be given."

    mesh = two_blocks()

    with pytest.raises(ValueError):
        SolidBodyContact(surface(mesh), surface(mesh))


def test_pair_requires_a_boundary_region():
    "A surface pair requires a field on a boundary region for both contact surfaces."

    mesh = two_blocks()
    volume = fem.FieldContainer([fem.Field(fem.RegionHexahedron(mesh), dim=3)])

    with pytest.raises(TypeError):
        ContactSurfacePair(volume, surface(mesh))


def test_requires_a_plane_strain_or_axisymmetric_field():
    "A cartesian field is not valid for a boundary region of a two-dimensional mesh."

    mesh = fem.Rectangle(n=3)
    quad = fem.FieldContainer([fem.Field(fem.RegionQuadBoundary(mesh), dim=2)])

    with pytest.raises(TypeError, match="FieldPlaneStrain"):
        SolidBodyContact(quad, quad, penalty=1.0)


def test_requires_a_two_or_three_dimensional_mesh():
    "Only boundary regions of two- and three-dimensional meshes are supported."

    mesh = fem.Rectangle(n=3)
    region = fem.RegionQuadBoundary(mesh)
    quad = fem.FieldContainer([fem.FieldPlaneStrain(region, dim=2)])

    region.mesh.dim = 1

    with pytest.raises(NotImplementedError, match="1d mesh"):
        SolidBodyContact(quad, quad, penalty=1.0)


def test_requires_a_cartesian_field_in_3d():
    "A plane strain field is not valid for a boundary region of a 3d mesh."

    mesh = two_blocks()
    region = fem.RegionHexahedronBoundary(mesh)
    plane = fem.FieldContainer([fem.FieldPlaneStrain(region, dim=3)])

    with pytest.raises(TypeError, match="`Field`"):
        SolidBodyContact(plane, plane, penalty=1.0)


def test_requires_equal_field_types():
    "The fields of both contact surfaces must be of the same type."

    mesh = fem.Rectangle(n=3)
    region = fem.RegionQuadBoundary(mesh)
    plane = fem.FieldContainer([fem.FieldPlaneStrain(region, dim=2)])
    axi = fem.FieldContainer([fem.FieldAxisymmetric(region, dim=2)])

    with pytest.raises(TypeError, match="same type"):
        SolidBodyContact(plane, axi, penalty=1.0)


def test_requires_equal_cell_types():
    "The meshes of both boundary regions must be of the same cell type."

    mesh = fem.Rectangle(n=3)
    quadratic = fem.mesh.convert(mesh, order=2, calc_midfaces=True)

    linear = fem.FieldContainer(
        [fem.FieldPlaneStrain(fem.RegionQuadBoundary(mesh), dim=2)]
    )
    biquadratic = fem.FieldContainer(
        [fem.FieldPlaneStrain(fem.RegionBiQuadraticQuadBoundary(quadratic), dim=2)]
    )

    with pytest.raises(TypeError, match="cell types"):
        SolidBodyContact(linear, biquadratic, penalty=1.0)


def test_warns_for_a_single_body():
    "No contact is detected if all faces belong to the same body."

    mesh = fem.Cube(a=(0, 0, 0), b=(1, 1, 1), n=(3, 3, 3))

    with pytest.warns(UserWarning, match="same body"):
        SolidBodyContact(surface(mesh), surface(mesh), penalty=1.0)


def test_self_contact_does_not_warn():
    "A single body is a valid contact surface if self-contact is considered."

    mesh = fem.Cube(a=(0, 0, 0), b=(1, 1, 1), n=(3, 3, 3))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        SolidBodyContact(
            surface(mesh),
            surface(mesh),
            penalty=1.0,
            self_contact=True,
            max_distance=0.5,
        )


def test_bodies_of_the_two_blocks():
    "The two blocks of the mesh are identified as two separate bodies."

    mesh = two_blocks()
    contact = SolidBodyContact(surface(mesh), surface(mesh), penalty=1.0)

    pair = contact.pairs[0]

    assert len(np.unique(pair.body)) == 2
    assert len(np.unique(pair.body_primary)) == 2


def test_single_body_without_self_contact():
    "A single body is never in contact with itself by default."

    mesh = fem.Cube(a=(0, 0, 0), b=(1, 1, 1), n=(3, 3, 3))
    field, solid = solid_body(mesh)

    with pytest.warns(UserWarning, match="same body"):
        contact = SolidBodyContact(surface(mesh), surface(mesh), items=[solid])

    assert contact.assemble.vector().nnz == 0
    assert contact.results.npoints_in_contact == 0


def test_single_body_with_self_contact():
    "The faces of a single body are searched if self-contact is considered."

    mesh = fem.Cube(a=(0, 0, 0), b=(1, 1, 1), n=(3, 3, 3))
    field, solid = solid_body(mesh)

    # the maximum distance must be smaller than the thickness of the body
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        contact = SolidBodyContact(
            surface(mesh),
            surface(mesh),
            items=[solid],
            self_contact=True,
            max_distance=0.5,
        )

    # a block at rest does not penetrate itself
    assert contact.assemble.vector().nnz == 0
    assert contact.results.npoints_in_contact == 0


def test_self_contact_warns_if_max_distance_exceeds_the_thickness():
    """The opposite faces of a body are detected as penetrated ones if the maximum
    distance exceeds the thickness of the body (here, the maximum distance exceeds the
    edge length of the block)."""

    mesh = fem.Cube(a=(0, 0, 0), b=(1, 1, 1), n=(3, 3, 3))
    field, solid = solid_body(mesh)

    with pytest.warns(UserWarning, match="self-contact in the undeformed"):
        contact = SolidBodyContact(solid, self_contact=True, max_distance=1.5)

    # the check doesn't change the state of the contact search
    assert np.all(contact.pairs[0].face == -1)


def test_estimated_penalty_with_a_multiplier():
    "The multiplier of an item is applied on its stiffness matrix."

    mesh = two_blocks()
    field, solid = solid_body(mesh)
    secondary, primary = surfaces(mesh, masked=False)

    pressure = fem.SolidBodyPressure(field=surface(mesh))
    contact = SolidBodyContact(secondary, primary, items=[solid, pressure])

    assert pressure.assemble.multiplier is not None
    assert contact.update_penalty() > 0


def test_is_an_item():
    "The contact fulfils the interface of an item of FElupe."

    mesh = two_blocks()
    field, solid = solid_body(mesh)
    contact = SolidBodyContact(*surfaces(mesh, masked=True), items=[solid])

    assert isinstance(contact, fem.mechanics.Item)


@pytest.mark.parametrize("two_pass", [False, True])
def test_checkpoint_and_restore(two_pass):
    "A restore resets the assigned faces, the results and the cached kinematics."

    mesh = two_blocks()
    field, solid = solid_body(mesh)
    contact = SolidBodyContact(
        *surfaces(mesh, masked=True), items=[solid], two_pass=two_pass
    )
    compress(mesh, field, solid, contact, move=-0.1, num=1)

    checkpoint = contact.checkpoint()
    faces = [pair.face.copy() for pair in contact.pairs]
    gap = contact.results.gap
    npoints = contact.results.npoints_in_contact

    assert npoints > 0

    # the blocks are separated in the undeformed configuration
    contact.field[0].values = np.zeros_like(contact.field[0].values)
    contact.assemble.vector()

    assert contact.results.npoints_in_contact == 0
    assert all(np.all(pair.face == -1) for pair in contact.pairs)

    contact.restore(checkpoint)

    for pair, face in zip(contact.pairs, faces):
        np.testing.assert_array_equal(pair.face, face)

    for restored, g in zip(contact.results.gap, gap):
        np.testing.assert_array_equal(restored, g)

    assert contact.results.npoints_in_contact == npoints
    assert contact.results.force is None
    assert contact.results.stiffness is None

    # the kinematics are re-evaluated and the checkpoint is not modified by them
    contact.assemble.vector()

    assert contact.results.npoints_in_contact == 0
    for face, checkpoint_face in zip(faces, checkpoint["faces"]):
        np.testing.assert_array_equal(checkpoint_face, face)


@pytest.mark.parametrize("linesearch", [False, True])
def test_cutback(monkeypatch, linesearch):
    "A large increment is recovered by the plugins of FElupe."

    restored = []
    restore = SolidBodyContact.restore

    def spy(self, checkpoint):
        restored.append(checkpoint)
        return restore(self, checkpoint)

    monkeypatch.setattr(SolidBodyContact, "restore", spy)

    cutback = fem.CutbackPlugin()
    plugins = [cutback, fem.LinesearchPlugin()] if linesearch else [cutback]
    # the first iteration moves the upper block rigidly by the whole increment, i.e. it
    # penetrates the lower block by 0.43, which is more than the maximum distance (the
    # size of a face). the contact is detected by the crossing criterion
    contact, values = solve(masked=True, move=-0.45, num=1, plugins=plugins)
    assert 0.43 > contact.max_distance

    assert contact.results.npoints_in_contact > 0
    assert np.isclose(values[:, 2].min(), -0.45)

    # without the line search, the increment fails and the contact is restored
    if not linesearch:
        assert sum(cutback.cutbacks) > 0
        assert len(restored) == sum(cutback.cutbacks)


def test_penalty_mixed():
    "The dual fields of mixed items are condensed for the estimated stiffness."

    mesh = two_blocks()
    region = fem.RegionHexahedron(mesh)
    umat = fem.NeoHooke(mu=1.0)

    field = fem.FieldContainer([fem.Field(region, dim=3)])
    solid = fem.SolidBodyNearlyIncompressible(umat, field, bulk=5000.0)

    mixed = fem.FieldsMixed(region, n=3)
    solid_mixed = fem.SolidBody(fem.NearlyIncompressible(umat, bulk=5000.0), mixed)

    # the dual fields are constant per cell, i.e. the condensed stiffness is equal to
    # the stiffness of the nearly incompressible solid body
    penalty = [
        SolidBodyContact(*surfaces(mesh, masked=False), items=[item]).update_penalty()
        for item in [solid, solid_mixed]
    ]
    assert np.isclose(penalty[1], penalty[0])

    # the volumetric part of the stiffness is not contained in the displacement block
    displacement = fem.SolidBody(umat, fem.FieldContainer([fem.Field(region, dim=3)]))
    contact = SolidBodyContact(*surfaces(mesh, masked=False), items=[displacement])
    assert penalty[1] > 100 * contact.update_penalty()

    # the items of a Nitsche contact may contain a mixed-field solid body
    stiffness = [
        SolidBodyContactNitsche(solid, items=[item]).update_stiffness()
        for item in [solid, solid_mixed]
    ]
    np.testing.assert_allclose(stiffness[1], stiffness[0])


@pytest.mark.parametrize("kind", ["hexahedron", "mini", "quadratic-tetra"])
def test_condensed_diagonal(kind):
    "The condensed diagonal entries are equal to a dense static condensation."

    mesh = fem.Cube(n=3)
    regions = {
        "hexahedron": lambda: fem.RegionHexahedron(mesh),
        "mini": lambda: fem.RegionTetraMINI(mesh.triangulate().add_midpoints_volumes()),
        "quadratic-tetra": lambda: fem.RegionQuadraticTetra(
            mesh.triangulate().add_midpoints_edges()
        ),
    }

    field = fem.FieldsMixed(regions[kind](), n=3)
    umat = fem.NearlyIncompressible(fem.NeoHooke(mu=1.0), bulk=5000.0)
    stiffness = fem.SolidBody(umat, field).assemble.matrix()

    # a dense static condensation of all degrees of freedom of the dual fields
    ndof = field[0].values.size
    K = stiffness.toarray()
    dual = np.flatnonzero(np.any(K[ndof:, ndof:] != 0, axis=1)) + ndof
    expected = np.diag(
        K[:ndof, dual] @ np.linalg.solve(K[dual][:, dual], K[dual, :ndof])
    )

    dof = np.arange(ndof)
    values = condensed_diagonal(stiffness, ndof, dof)
    np.testing.assert_allclose(
        values, expected, rtol=1e-8, atol=1e-8 * abs(expected).max()
    )

    # the matrix of the dual fields is indefinite, the condensed part is subtracted
    # and hence the diagonal entries of the condensed stiffness matrix are increased
    assert np.all(values < 0)

    # chunks of single right-hand sides and a subset of the degrees of freedom
    subset = dof[::7]
    chunked = condensed_diagonal(stiffness, ndof, subset, size=1)
    np.testing.assert_allclose(chunked, values[subset])


def test_condensed_diagonal_special_cases():
    "The diagonal entries are zero without (invertible) dual fields."

    Kuu = np.diag([4.0, 5.0, 6.0])
    Kud = np.array([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
    Kdd = np.array([[2.0, 0.0], [0.0, 4.0]])
    K = np.block([[Kuu, Kud], [Kud.T, Kdd]])
    dof = np.arange(3)

    expected = np.diag(Kud @ np.linalg.solve(Kdd, Kud.T))
    np.testing.assert_allclose(condensed_diagonal(csr_matrix(K), 3, dof), expected)

    # a stiffness matrix without dual fields and an empty list of degrees of freedom
    assert np.all(condensed_diagonal(csr_matrix(Kuu), 3, dof) == 0)
    assert condensed_diagonal(csr_matrix(K), 3, dof[:0]).size == 0

    # explicitly stored zeros of the dual fields don't count as stiffness
    Z = csr_matrix(K)
    Z[3:, 3:] = csr_matrix((2, 2))
    Z[3, 3] = 0.0
    assert np.all(condensed_diagonal(Z, 3, dof) == 0)

    # a dual field without stiffness is not condensed
    K1 = K.copy()
    K1[4, 4] = 0.0
    expected = np.diag(Kud[:, :1] @ Kud[:, :1].T / Kdd[0, 0])
    np.testing.assert_allclose(condensed_diagonal(csr_matrix(K1), 3, dof), expected)

    # a singular matrix of the dual fields is not condensed
    K2 = K.copy()
    K2[3:, 3:] = 1.0
    assert np.all(condensed_diagonal(csr_matrix(K2), 3, dof) == 0)
