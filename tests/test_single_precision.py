# SPDX-License-Identifier: GPL-3.0-or-later

import felupe as fem
import numpy as np
import pytest

from felupe_contact import SolidBodyContact, SolidBodyContactNitsche


def pad_on_plate(dtype, E=1e5):
    "Return a rubber pad pressed on a steel plate in plane strain (adtzlr/felupe-contact#16)."

    plate = fem.Rectangle(a=(0, 0), b=(1, 2), n=(6, 11))
    pad = fem.Rectangle(a=(1.02, 0.4), b=(2.02, 1.6), n=(6, 7))
    fp = fem.FieldContainer(
        [fem.FieldPlaneStrain(fem.RegionQuad(plate).astype(dtype), dim=2, dtype=dtype)]
    )
    fr = fem.FieldContainer(
        [fem.FieldPlaneStrain(fem.RegionQuad(pad).astype(dtype), dim=2, dtype=dtype)]
    )
    field = fem.field.merge([fp, fr])
    steel = fem.SolidBody(fem.LinearElasticLargeStrain(E=E, nu=0.3), fp)
    rubber = fem.SolidBody(fem.NeoHooke(mu=1, bulk=50), fr)
    contact = SolidBodyContact(rubber, steel)

    x = field.mesh_container.points[:, 0]
    boundaries = {
        "fixed": fem.Boundary(field[0], mask=np.isclose(x, 0)),
        "clamped": fem.Boundary(field[0], mask=np.isclose(x, 2.02), skip=(1, 0)),
        "move": fem.Boundary(field[0], mask=np.isclose(x, 2.02), skip=(0, 1)),
    }

    return field, steel, rubber, contact, boundaries


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_assemble_dtype_of_the_field(dtype):
    field, steel, rubber, contact, boundaries = pad_on_plate(dtype)

    # a pressed state, i.e. the contact is active
    field[0].values[field.mesh_container.points[:, 0] > 1.0, 0] = dtype(-0.1)

    vector = contact.assemble.vector(field)
    matrix = contact.assemble.matrix(field)

    assert vector.nnz > 0
    assert vector.dtype == dtype
    assert matrix.dtype == dtype
    assert contact.results.force.dtype == dtype
    assert contact.results.stiffness.dtype == dtype


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_assemble_dtype_without_contact(dtype):
    field, steel, rubber, contact, boundaries = pad_on_plate(dtype)

    assert contact.assemble.vector(field).dtype == dtype
    assert contact.assemble.matrix(field).dtype == dtype


def test_the_precision_of_the_force_vector_is_unchanged():
    f32 = pad_on_plate(np.float32)
    f64 = pad_on_plate(np.float64)

    for field, *_, contact, _ in (f32, f64):
        field[0].values[field.mesh_container.points[:, 0] > 1.0, 0] = -0.1
        contact.assemble.vector(field)
        contact.assemble.matrix(field)

    assert np.allclose(
        f32[3].results.force.toarray(), f64[3].results.force.toarray(), atol=1e-4
    )
    assert np.allclose(
        f32[3].results.stiffness.toarray(),
        f64[3].results.stiffness.toarray(),
        rtol=1e-3,
        atol=1e-4,
    )


def test_stiff_body_in_single_precision_converges():
    "The Newton-Raphson method stalled for a steel plate in float32 (felupe-contact#16)."

    forces = {}

    for dtype in [np.float32, np.float64]:
        field, steel, rubber, contact, boundaries = pad_on_plate(dtype)
        move = fem.math.linsteps([0, -0.32], num=8)
        step = fem.Step(
            items=[steel, rubber, contact],
            ramp={boundaries["move"]: move},
            boundaries=boundaries,
        )
        job = fem.CharacteristicCurve(steps=[step], boundary=boundaries["move"])
        job.evaluate(x0=field, tol=0.01)
        forces[dtype] = float(np.ravel(job.y[-1])[0])

    assert np.isclose(forces[np.float32], forces[np.float64], rtol=1e-2)


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("friction", [0.0, 0.3])
def test_nitsche_dtype_of_the_field(friction, mixed):
    dtype = np.float32
    block = fem.Rectangle(a=(0, 0), b=(1, 1), n=(4, 4))
    mesh = fem.MeshContainer(
        [block, fem.Rectangle(a=(0.1, 0.98), b=(0.9, 1.5), n=(3, 3))], merge=True
    ).stack()
    region = fem.RegionQuad(mesh).astype(dtype)

    if mixed:
        field = fem.FieldsMixed(region, n=3, planestrain=True, dtype=dtype)
        umat = fem.NearlyIncompressible(fem.NeoHooke(mu=1.0), bulk=50.0)
    else:
        field = fem.FieldContainer([fem.FieldPlaneStrain(region, dim=2, dtype=dtype)])
        umat = fem.NeoHooke(mu=1.0, bulk=50.0)

    solid = fem.SolidBody(umat, field)
    contact = SolidBodyContactNitsche(solid, max_distance=0.4, friction=friction)

    field[0].values[mesh.points[:, 1] > 1.0, 1] = dtype(-0.1)
    field[0].values[mesh.points[:, 1] > 1.0, 0] = dtype(0.05)

    assert contact.assemble.vector(contact.field).dtype == dtype
    assert contact.assemble.matrix(contact.field).dtype == dtype
