# SPDX-License-Identifier: GPL-3.0-or-later

import warnings

import felupe as fem
import numpy as np
import pytest

from felupe_contact import SolidBodyContact, SolidBodyContactNitsche
from felupe_contact._boundary import (
    BOUNDARY_REGIONS,
    boundary_region,
    contact_surface,
)
from felupe_contact._solidbody_contact import (
    ContactSurfacePair,
    body_labels,
    disjoint_cells,
)


def two_blocks():
    "Return the mesh of a block which is placed on top of a bigger block."

    bottom = fem.Cube(a=(0, 0, 0), b=(1, 1, 1), n=(4, 4, 3))
    top = fem.Cube(a=(0.15, 0.15, 1.02), b=(0.85, 0.85, 1.62), n=(3, 3, 3))

    return fem.MeshContainer([bottom, top], merge=True)


def solid_body(region):
    "Return the field and the solid body of a region."

    field = fem.FieldContainer([fem.Field(region, dim=3)])
    solid = fem.SolidBody(umat=fem.NeoHooke(mu=1.0, bulk=50.0), field=field)

    return field, solid


def surface(mesh, mask=None):
    "Return a field container on a boundary region of a mesh."

    region = fem.RegionHexahedronBoundary(mesh, mask=mask)

    return fem.FieldContainer([fem.Field(region, dim=3)])


def compress(field, items, move=-0.3, num=3):
    "Move the top face of the upper block downwards."

    z = field.region.mesh.points[:, 2]
    boundaries = {
        "fixed": fem.Boundary(field[0], fz=0.0),
        "clamped": fem.Boundary(field[0], fz=z.max(), skip=(0, 0, 1)),
        "move": fem.Boundary(field[0], fz=z.max(), skip=(1, 1, 0)),
    }
    step = fem.Step(
        items=items,
        ramp={boundaries["move"]: fem.math.linsteps([0, move], num=num)},
        boundaries=boundaries,
    )
    fem.Job(steps=[step]).evaluate(verbose=0)

    return field[0].values.copy()


def test_solid_body_uses_all_faces():
    """A contact of a solid body is equal to a contact of boundary regions with all
    faces on the outline of the mesh, see Ex. 2."""

    mesh = two_blocks().stack()

    field, solid = solid_body(fem.RegionHexahedron(mesh))
    contact = SolidBodyContact(solid)
    values = compress(field, [solid, contact])

    assert contact.items == [solid]
    assert contact.field.region.mesh.ncells == surface(mesh).region.mesh.ncells

    reference_field, reference_solid = solid_body(fem.RegionHexahedron(mesh))
    reference = SolidBodyContact(surface(mesh), surface(mesh), items=[reference_solid])
    reference_values = compress(reference_field, [reference_solid, reference])

    assert contact.results.npoints_in_contact == reference.results.npoints_in_contact
    assert contact.results.npoints_in_contact == 32
    assert np.allclose(values, reference_values)


def test_solid_body_with_masks():
    """A contact of a solid body with masks is equal to a contact of masked boundary
    regions, see Ex. 1."""

    mesh = two_blocks().stack()
    secondary = np.logical_and(mesh.z > 1.0, mesh.z < 1.1)
    primary = np.isclose(mesh.z, 1.0)

    field, solid = solid_body(fem.RegionHexahedron(mesh))
    contact = SolidBodyContact(solid, mask=secondary, mask_primary=primary)
    values = compress(field, [solid, contact])

    reference_field, reference_solid = solid_body(fem.RegionHexahedron(mesh))
    reference = SolidBodyContact(
        surface(mesh, mask=secondary),
        surface(mesh, mask=primary),
        items=[reference_solid],
    )
    reference_values = compress(reference_field, [reference_solid, reference])

    assert contact.field is not contact.field_primary
    assert contact.results.npoints_in_contact == 16
    assert np.allclose(values, reference_values)


def test_solid_body_with_a_mask_only():
    """Without a primary solid body and without a primary mask, the masked secondary
    surface is also the primary surface."""

    mesh = two_blocks().stack()
    field, solid = solid_body(fem.RegionHexahedron(mesh))

    mask = np.logical_and(mesh.z > 0.9, mesh.z < 1.1)
    contact = SolidBodyContact(solid, mask=mask)

    assert contact.field_primary is contact.field
    assert (
        contact.field.region.mesh.ncells == surface(mesh, mask=mask).region.mesh.ncells
    )


def test_two_solid_bodies_of_sub_meshes():
    """A contact of the solid bodies of two sub-meshes is equal to a contact of the
    boundary regions of the sub-meshes, see Ex. 3."""

    container = two_blocks()

    def solve(contact_of):
        fields, solids = zip(*[solid_body(fem.RegionHexahedron(m)) for m in container])
        field = fem.field.merge(list(fields))
        contact = contact_of(solids)

        return contact, solids, compress(field, [*solids, contact])

    contact, solids, values = solve(lambda solids: SolidBodyContact(*solids))

    reference, _, reference_values = solve(
        lambda solids: SolidBodyContact(
            *[surface(m) for m in container], items=list(solids)
        )
    )

    assert contact.items == list(solids)
    assert contact.results.npoints_in_contact == 16
    assert contact.results.npoints_in_contact == reference.results.npoints_in_contact
    assert np.allclose(values, reference_values)


def test_items_of_the_same_solid_body_are_not_repeated():
    "A solid body which is given for both surfaces is used only once as an item."

    mesh = two_blocks().stack()
    field, solid = solid_body(fem.RegionHexahedron(mesh))

    contact = SolidBodyContact(solid, solid)

    assert contact.items == [solid]


def test_given_items_are_kept():
    "The given items are used instead of the solid bodies."

    mesh = two_blocks().stack()
    field, solid = solid_body(fem.RegionHexahedron(mesh))
    other_field, other_solid = solid_body(fem.RegionHexahedron(mesh))

    contact = SolidBodyContact(solid, items=[other_solid])

    assert contact.items == [other_solid]


def test_field_container_on_the_region_of_a_solid_body():
    """A field container on the region of a solid body is supported, the penalty
    stiffness must be given."""

    mesh = two_blocks().stack()
    field, solid = solid_body(fem.RegionHexahedron(mesh))

    with pytest.raises(ValueError, match="penalty"):
        SolidBodyContact(field)

    contact = SolidBodyContact(field, penalty=1.0)

    assert contact.items is None
    assert type(contact.field.region) is fem.RegionHexahedronBoundary


def test_mixed_field_container():
    """The displacement field of a mixed field container is used, i.e. the contact
    surface has a single field which is linked to the first field."""

    mesh = two_blocks().stack()
    field = fem.FieldsMixed(fem.RegionHexahedron(mesh), n=3)
    solid = fem.SolidBody(
        umat=fem.ThreeFieldVariation(fem.NeoHooke(mu=1.0, bulk=50.0)), field=field
    )

    contact = SolidBodyContact(solid)

    assert len(contact.field.fields) == 1
    assert contact.field[0].values is field[0].values

    compress(field, [solid, contact])

    assert contact.results.npoints_in_contact == 32


def bonded_rubber_metal(solve=True, cls=SolidBodyContact, **kwargs):
    """Compress a rubber block which is bonded to a metal plate on the left half of its
    bottom face (plane strain). Both solid bodies share the points of the bonded
    interface. A wedge-shaped gap opens between the free bottom face of the rubber and
    the metal plate on the right half. Return the contact and the force."""

    metal = fem.Rectangle(a=(0, 0), b=(1, 0.3), n=(11, 4))
    rubber = fem.Rectangle(a=(0, 0.3), b=(1, 0.8), n=(11, 6))
    free = np.isclose(rubber.points[:, 1], 0.3) & (rubber.points[:, 0] > 0.5)
    rubber.points[free, 1] += 0.03 * (rubber.points[free, 0] - 0.5) / 0.5

    container = fem.MeshContainer([metal, rubber], merge=True)
    mesh = container.stack()
    field = fem.FieldContainer([fem.FieldPlaneStrain(fem.RegionQuad(mesh), dim=2)])

    solids = []
    umats = [fem.LinearElasticLargeStrain(E=1e3, nu=0.3), fem.NeoHooke(mu=1, bulk=50)]
    for m, umat in zip(container.meshes, umats):
        f = fem.FieldContainer([fem.FieldPlaneStrain(fem.RegionQuad(m), dim=2)])
        f.link(field)
        solids.append(fem.SolidBody(umat, f))

    steel, rubber = solids
    contact = cls(rubber, steel, **kwargs)

    if not solve:
        return contact, None

    boundaries = {
        "fixed": fem.Boundary(field[0], fy=0.0),
        "top": fem.Boundary(field[0], fy=0.8, skip=(0, 1)),
        "move": fem.Boundary(field[0], fy=0.8, skip=(1, 0)),
    }
    step = fem.Step(
        items=[steel, rubber, contact],
        ramp={boundaries["move"]: fem.math.linsteps([0, -0.1], num=10)},
        boundaries=boundaries,
    )
    job = fem.CharacteristicCurve(steps=[step], boundary=boundaries["move"])
    job.evaluate(x0=field, verbose=0)

    return contact, job.y[-1]


def test_bonded_solid_bodies_are_different_bodies():
    """Two solid bodies which share points, e.g. a rubber block which is bonded to a
    metal plate, are different bodies. The free surface of the rubber touches the metal
    plate without self-contact, the faces at the bonded interface are skipped."""

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        contact, force = bonded_rubber_metal()

    pair = contact.pairs[0]
    assert len(np.unique(pair.body)) == len(np.unique(pair.body_primary)) == 1
    assert pair.body[0] != pair.body_primary[0]
    assert pair.shared

    # only the integration points of the free bottom face of the rubber are in contact
    kinematics = contact._kinematics[0]
    assert contact.results.npoints_in_contact > 0
    assert np.all(kinematics["points"][0] > 0.5)
    assert np.all(kinematics["points"][1] < 0.31)
    assert -0.02 * contact.size < contact.results.gap[0].min() < 0

    # equal to the contact of the connected body with self-contact, i.e. the bonded
    # solid bodies were a single body before
    reference, reference_force = bonded_rubber_metal(self_contact=True)
    assert reference.results.npoints_in_contact == contact.results.npoints_in_contact
    assert np.allclose(reference_force, force)


def test_bonded_solid_bodies_with_two_passes():
    """The labels of the bodies are shared by both passes, with exchanged roles of the
    surfaces."""

    contact, force = bonded_rubber_metal(solve=False, two_pass=True)
    first, second = contact.pairs

    assert np.array_equal(first.labels[0], second.labels[1])
    assert np.array_equal(first.labels[1], second.labels[0])
    assert np.array_equal(first.body, second.body_primary)
    assert np.array_equal(first.body_primary, second.body)
    assert first.shared and second.shared

    # the coincident faces of the bonded interface are neighbours, i.e. no contact in
    # the undeformed configuration
    contact.assemble.vector()
    assert contact.results.npoints_in_contact == 0

    # both passes converge and the force is close to the force of a single pass (#23)
    contact, force = bonded_rubber_metal(two_pass=True)
    reference, reference_force = bonded_rubber_metal()

    assert contact.results.npoints_in_contact > 0
    assert all(gap is not None for gap in contact.results.gap)
    assert np.allclose(force, reference_force, rtol=1e-2)


def test_penalty_skips_the_bonded_interface():
    """The points of a bonded interface carry the stiffness of both solid bodies. They
    are skipped by the estimate of the penalty stiffness, i.e. the penalty stiffness is
    estimated from the stiffness of the rubber and not from the stiffness of the metal
    (#23)."""

    contact, force = bonded_rubber_metal(solve=False)
    pair = contact.pairs[0]

    # the points of the bonded interface are located on the bottom face of the rubber
    x = contact.field.region.mesh.points[pair.interface]
    assert len(pair.interface) == 6
    assert np.allclose(x[:, 1], 0.3) and np.all(x[:, 0] <= 0.5)

    penalty = contact.update_penalty()

    # the estimate of the rubber surface without the points of the interface
    diagonal = np.abs(contact._diagonal())
    own = np.setdiff1d(pair.points, pair.interface)
    expected = diagonal[pair.dof[own].ravel()].mean() * len(pair.points) / pair.area
    assert np.isclose(penalty, contact.penalty_scale * expected)

    # the penalty stiffness is estimated from the softer body, i.e. from the rubber
    metal = np.setdiff1d(pair.points_primary, pair.interface)
    stiff = diagonal[pair.dof[metal].ravel()].mean() * len(metal) / pair.area_primary
    assert stiff > 10 * expected

    # the stiff metal at the points of the interface would increase the estimate
    included = diagonal[pair.dof[pair.points].ravel()].mean()
    assert included * len(pair.points) / pair.area > 5 * expected


def test_nitsche_stiffness_skips_the_bonded_interface():
    """The stiffness of the bodies of a Nitsche contact skips the points of a bonded
    interface, i.e. the weights of both passes are dominated by the soft rubber and
    the bonded rubber-metal part converges (#23)."""

    # the coincident faces of the bonded interface are not shared faces of the contact
    # surfaces, i.e. no warning is raised
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        contact, force = bonded_rubber_metal(cls=SolidBodyContactNitsche)

    pair = contact.pairs[0]
    assert len(contact.pairs) == 2

    rubber, metal = contact.stiffness[[pair.body[0], pair.body_primary[0]]]
    assert metal > 30 * rubber
    assert np.isclose(contact.penalty, contact.penalty_scale * rubber)

    reference, reference_force = bonded_rubber_metal()
    assert contact.results.npoints_in_contact > 0
    assert np.allclose(force, reference_force, rtol=1e-2)


def test_body_labels_of_disjoint_cells():
    """The cells of two solid bodies without a common cell are labelled separately, also
    if they share points. Otherwise, the bodies are the connected bodies."""

    container = fem.MeshContainer(
        [fem.Rectangle(n=3), fem.Rectangle(a=(1, 0), b=(2, 1), n=3)], merge=True
    )
    mesh = container.stack()
    cells = [m.cells for m in container.meshes]

    assert disjoint_cells(*cells)
    assert not disjoint_cells(cells[0], cells[0])
    assert not disjoint_cells(cells[0], cells[0][:, ::-1].copy())
    assert not disjoint_cells(mesh.cells, cells[1])
    assert disjoint_cells(cells[0], np.zeros((0, 3), dtype=int))

    # connected by the shared points
    labels, labels_primary = body_labels(cells, mesh.npoints)
    assert labels is labels_primary
    assert len(np.unique(labels[mesh.cells])) == 1

    labels, labels_primary = body_labels(cells, mesh.npoints, separate=True)
    assert len(np.unique(labels[cells[0]])) == 1
    assert len(np.unique(labels_primary[cells[1]])) == 1
    assert labels[cells[0]][0, 0] != labels_primary[cells[1]][0, 0]


def test_sub_meshes_of_a_body_are_a_single_body():
    """Two solid bodies with a common cell are not labelled separately, i.e. a solid body
    on a part of the mesh of another solid body belongs to the same body."""

    mesh = two_blocks().stack()
    field, solid = solid_body(fem.RegionHexahedron(mesh))

    lower = fem.Mesh(mesh.points, mesh.cells[:36], mesh.cell_type)
    region = fem.RegionHexahedron(lower)
    part = fem.FieldContainer([fem.Field(region, dim=3)])
    part.link(field)
    other = fem.SolidBody(umat=fem.NeoHooke(mu=1.0, bulk=50.0), field=part)

    contact = SolidBodyContact(solid, other)
    pair = contact.pairs[0]

    assert not pair.shared
    assert pair.labels[0] is pair.labels[1]


def test_a_body_with_a_cavity_is_a_single_body():
    """The cells of a solid body identify its connected bodies. The cells of a boundary
    region are disconnected for a body with an enclosed cavity and a wall of more than
    two cells, i.e. the inner surface is detected as another body which penetrates the
    outer surface (if the maximum distance exceeds the thickness of the wall)."""

    n, wall = 11, 3
    mesh = fem.Cube(n=n)
    centers = mesh.points[mesh.cells].mean(axis=1)
    h = 1 / (n - 1)
    cavity = np.all((centers > wall * h) & (centers < 1 - wall * h), axis=1)
    mesh.update(cells=mesh.cells[~cavity])

    field, solid = solid_body(fem.RegionHexahedron(mesh))
    with pytest.warns(UserWarning, match="same body"):
        contact = SolidBodyContact(solid)

    contact.assemble.vector()

    assert len(np.unique(contact.pairs[0].body)) == 1
    assert contact.results.npoints_in_contact == 0

    # the cells of the boundary region are not sufficient
    boundary = surface(mesh)
    boundary.link(field)
    reference = SolidBodyContact(boundary, items=[solid], max_distance=0.5)
    reference.assemble.vector()

    assert len(np.unique(reference.pairs[0].body)) == 2
    assert reference.results.npoints_in_contact > 0


def test_a_mask_requires_a_solid_body():
    "A mask is not supported for a field container on a boundary region."

    mesh = two_blocks().stack()

    with pytest.raises(ValueError, match="mask"):
        SolidBodyContact(surface(mesh), penalty=1.0, mask=np.ones(mesh.npoints, bool))

    with pytest.raises(ValueError, match="mask"):
        SolidBodyContact(
            surface(mesh), penalty=1.0, mask_primary=np.ones(mesh.npoints, bool)
        )


def test_requires_a_solid_body_or_a_field_container():
    "A mesh is neither a solid body nor a field container."

    mesh = two_blocks().stack()

    with pytest.raises(TypeError, match="solid body"):
        SolidBodyContact(mesh, penalty=1.0)


@pytest.mark.parametrize("region, boundary", list(BOUNDARY_REGIONS.items()))
def test_boundary_regions(region, boundary):
    "The boundary region of a region is looked up."

    if "Hexahedron" in region.__name__:
        mesh = fem.Cube(n=3)
        convert = {
            fem.RegionQuadraticHexahedron: dict(
                order=2, calc_midfaces=False, calc_midvolumes=False
            ),
            fem.RegionTriQuadraticHexahedron: dict(
                order=2, calc_midfaces=True, calc_midvolumes=True
            ),
        }
    else:
        mesh = fem.Rectangle(n=3)
        convert = {
            fem.RegionQuadraticQuad: dict(order=2, calc_midfaces=False),
            fem.RegionBiQuadraticQuad: dict(order=2, calc_midfaces=True),
        }

    if region in convert:
        mesh = fem.mesh.convert(mesh, **convert[region])

    # the meshes of triangles and tetrahedrons
    if "Tetra" in region.__name__:
        mesh = fem.Cube(n=3).triangulate()

    if "Triangle" in region.__name__:
        mesh = fem.Rectangle(n=3).triangulate()

    if "Quadratic" in region.__name__ and mesh.cell_type in ["triangle", "tetra"]:
        mesh = mesh.add_midpoints_edges()

    # the bubble points of the MINI elements
    if region is fem.RegionTriangleMINI:
        mesh = mesh.add_midpoints_faces()

    if region is fem.RegionTetraMINI:
        mesh = mesh.add_midpoints_volumes()

    mask = mesh.points[:, 0] > 0.9

    assert type(boundary_region(region(mesh))) is boundary
    assert boundary_region(region(mesh), mask=mask).mesh.ncells == (
        boundary(mesh, mask=mask).mesh.ncells
    )


def test_boundary_region_of_a_subclass():
    "The boundary region of a subclass of a region of FElupe is looked up."

    class MyRegion(fem.RegionHexahedron):
        pass

    region = boundary_region(MyRegion(fem.Cube(n=3)))

    assert type(region) is fem.RegionHexahedronBoundary


def test_boundary_region_of_an_unsupported_region():
    "No boundary region is available for a region with constant shape functions."

    with pytest.raises(NotImplementedError, match="RegionConstantHexahedron"):
        boundary_region(fem.RegionConstantHexahedron(fem.Cube(n=3)))


@pytest.mark.parametrize("bubble_multiplier", [0.1, 0.5])
def test_boundary_region_of_a_mini_region(bubble_multiplier):
    """The boundary region of a MINI region keeps the bubble point of a cell and the
    scale of its bubble function, the faces are linear triangles."""

    mesh = fem.Cube(n=3).triangulate().add_midpoints_volumes()
    region = fem.RegionTetraMINI(mesh, bubble_multiplier=bubble_multiplier)
    boundary = boundary_region(region)

    assert type(boundary) is fem.RegionTetraMINIBoundary
    assert boundary.element.bubble_multiplier == bubble_multiplier
    assert boundary.mesh.cells.shape[1] == 5
    assert boundary.mesh.cells_faces.shape[1] == 3
    assert boundary.quadrature.npoints == 3

    # the shape function of the bubble point is zero on the faces
    assert np.allclose(boundary.h[-1], 0.0)


def test_contact_surface_of_a_boundary_region():
    "A field container on a boundary region is a contact surface."

    mesh = two_blocks().stack()
    container = surface(mesh)

    field, cells = contact_surface(container)

    assert field is container
    assert cells is None


def test_surface_pair_uses_the_cells_of_the_boundary_regions():
    "Without cells, the bodies are identified by the cells of the boundary regions."

    mesh = two_blocks().stack()
    pair = ContactSurfacePair(surface(mesh), surface(mesh))

    assert len(np.unique(pair.body)) == 2
