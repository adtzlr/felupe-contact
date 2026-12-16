# SPDX-License-Identifier: GPL-3.0-or-later

import numpy as np
from felupe import (
    FieldAxisymmetric,
    FieldContainer,
    RegionBiQuadraticQuad,
    RegionBiQuadraticQuadBoundary,
    RegionBoundary,
    RegionHexahedron,
    RegionHexahedronBoundary,
    RegionQuad,
    RegionQuadBoundary,
    RegionQuadraticHexahedron,
    RegionQuadraticHexahedronBoundary,
    RegionQuadraticQuad,
    RegionQuadraticQuadBoundary,
    RegionQuadraticTetra,
    RegionQuadraticTetraBoundary,
    RegionQuadraticTriangle,
    RegionQuadraticTriangleBoundary,
    RegionTetra,
    RegionTetraBoundary,
    RegionTetraMINI,
    RegionTetraMINIBoundary,
    RegionTriangle,
    RegionTriangleBoundary,
    RegionTriangleMINI,
    RegionTriangleMINIBoundary,
    RegionTriQuadraticHexahedron,
    RegionTriQuadraticHexahedronBoundary,
    TetrahedronBoundaryQuadrature,
    TriangleBoundaryQuadrature,
)

# the boundary region which belongs to the region of a solid body
BOUNDARY_REGIONS = {
    RegionQuad: RegionQuadBoundary,
    RegionQuadraticQuad: RegionQuadraticQuadBoundary,
    RegionBiQuadraticQuad: RegionBiQuadraticQuadBoundary,
    RegionTriangle: RegionTriangleBoundary,
    RegionQuadraticTriangle: RegionQuadraticTriangleBoundary,
    RegionTriangleMINI: RegionTriangleMINIBoundary,
    RegionHexahedron: RegionHexahedronBoundary,
    RegionQuadraticHexahedron: RegionQuadraticHexahedronBoundary,
    RegionTriQuadraticHexahedron: RegionTriQuadraticHexahedronBoundary,
    RegionTetra: RegionTetraBoundary,
    RegionQuadraticTetra: RegionQuadraticTetraBoundary,
    RegionTetraMINI: RegionTetraMINIBoundary,
}

# the quadrature rules of the boundary regions of the simplex regions, which differ
# from the default quadrature rules of FElupe. a contact surface requires at least as
# many integration points per face as points per face, otherwise the faces are not
# able to resist all modes of a penetration. the default quadrature rules of FElupe
# are used for all other boundary regions.
BOUNDARY_QUADRATURES = {
    # two integration points per line (edge)
    RegionTriangleBoundary: lambda: TriangleBoundaryQuadrature(order=2),
    # three integration points per quadratic line (edge)
    RegionQuadraticTriangleBoundary: lambda: TriangleBoundaryQuadrature(order=4),
    # two integration points per line (edge) of a triangle-MINI, the shape function of
    # the bubble point is zero on the edges
    RegionTriangleMINIBoundary: lambda: TriangleBoundaryQuadrature(order=2),
    # three integration points per triangle
    RegionTetraBoundary: lambda: TetrahedronBoundaryQuadrature(order=2),
    # three integration points per triangle of a tetra-MINI, the shape function of the
    # bubble point is zero on the faces
    RegionTetraMINIBoundary: lambda: TetrahedronBoundaryQuadrature(order=2),
    # seven integration points per quadratic triangle (all weights are positive)
    RegionQuadraticTetraBoundary: lambda: TetrahedronBoundaryQuadrature(order=5),
}


def boundary_region(region, mask=None):
    """Return the boundary region of a region, see ``BOUNDARY_REGIONS``.

    Parameters
    ----------
    region : Region
        A region of a solid body, e.g. a :class:`~felupe.RegionHexahedron`.
    mask : ndarray of bool or None, optional
        A mask of the points of the mesh (default is None). Only the faces on the
        outline of the mesh with all their points in the mask are used. If None, all
        faces on the outline of the mesh are used.

    Returns
    -------
    RegionBoundary
        The boundary region, e.g. a :class:`~felupe.RegionHexahedronBoundary`.

    Notes
    -----
    The boundary region is looked up for the type of the region and for its base
    classes, i.e. a subclass of a region of FElupe is supported as well.

    The boundary regions of triangles and tetrahedrons are created with a quadrature
    rule which has at least as many integration points per face as points per face,
    see ``BOUNDARY_QUADRATURES``. The default quadrature rules of FElupe for these
    boundary regions use one integration point per face (edge) of a linear cell, which
    is not sufficient for a contact surface. The quadrature rules of all other boundary
    regions are the default quadrature rules of FElupe.

    Examples
    --------
    >>> import felupe as fem
    >>>
    >>> from felupe_contact._boundary import boundary_region
    >>>
    >>> mesh = fem.Cube(n=3)
    >>> boundary = boundary_region(fem.RegionHexahedron(mesh))
    >>> type(boundary).__name__
    'RegionHexahedronBoundary'

    >>> boundary.mesh.ncells
    24

    A face of a tetrahedron is integrated by three integration points.

    >>> boundary = boundary_region(fem.RegionTetra(mesh.triangulate()))
    >>> type(boundary).__name__
    'RegionTetraBoundary'

    >>> boundary.quadrature.npoints
    3

    The boundary region of a MINI element keeps the bubble point of a cell, but its
    faces are linear triangles because the bubble function is zero on the faces.

    >>> region = fem.RegionTetraMINI(mesh.triangulate().add_midpoints_volumes())
    >>> boundary = boundary_region(region)
    >>> type(boundary).__name__
    'RegionTetraMINIBoundary'

    >>> boundary.mesh.cells.shape[1], boundary.mesh.cells_faces.shape[1]
    (5, 3)
    """

    for cls in type(region).__mro__:
        if cls in BOUNDARY_REGIONS:
            boundary = BOUNDARY_REGIONS[cls]
            kwargs = {}

            if boundary in BOUNDARY_QUADRATURES:
                kwargs["quadrature"] = BOUNDARY_QUADRATURES[boundary]()

            # the boundary region of a MINI element takes the scale of the bubble
            # function of the region of the solid body
            if hasattr(region.element, "bubble_multiplier"):
                kwargs["bubble_multiplier"] = region.element.bubble_multiplier

            return boundary(region.mesh, mask=mask, **kwargs)

    names = ", ".join([f"`{cls.__name__}`" for cls in BOUNDARY_REGIONS])

    raise NotImplementedError(
        f"No boundary region is available for `{type(region).__name__}`. Supported "
        f"regions are {names}."
    )


def remove_faces_on_axis(boundary):
    r"""Remove the faces of an axisymmetric boundary region which lie on the axis of
    rotation, i.e. all points of a face are located at :math:`R = 0`.

    Parameters
    ----------
    boundary : RegionBoundary
        A boundary region of an axisymmetric solid body. The radial coordinate
        :math:`R` is the second coordinate of the points of the mesh.

    Returns
    -------
    RegionBoundary
        The boundary region without the faces on the axis of rotation. The boundary
        region is modified inplace.

    Raises
    ------
    ValueError
        If all faces of the boundary region lie on the axis of rotation.

    Notes
    -----
    A face on the axis of rotation is not a surface of the solid of revolution, it is
    located inside the solid, i.e. the material is connected across the axis and a
    contact is not possible on such a face. Its differential area :math:`dA = 2 \pi R\
    dS` is zero. Faces which touch the axis of rotation by a single point are kept,
    i.e. a contact on the axis of rotation is still possible at such a point. Their
    integration points are located inside the faces, i.e. at :math:`R > 0`.

    The radial coordinates of the points of the mesh are compared exactly with zero.
    The points on the axis of rotation must be located at :math:`R = 0`.

    Examples
    --------
    >>> import felupe as fem
    >>>
    >>> from felupe_contact._boundary import remove_faces_on_axis
    >>>
    >>> mesh = fem.Rectangle(n=3)
    >>> boundary = fem.RegionQuadBoundary(mesh)
    >>> boundary.mesh.ncells
    8

    >>> boundary = remove_faces_on_axis(boundary)
    >>> boundary.mesh.ncells
    6
    """

    mesh = boundary.mesh
    keep = ~np.all(mesh.points[mesh.cells_faces, 1] == 0, axis=1)

    if np.all(keep):
        return boundary

    if not np.any(keep):
        raise ValueError(
            "All faces of the contact surface lie on the axis of rotation (R = 0), "
            "hence no contact is possible."
        )

    faces = mesh.copy()
    faces.update(cells=mesh.cells[keep])
    faces.cells_faces = mesh.cells_faces[keep]

    boundary._selection = boundary._selection[keep]
    boundary.reload(mesh=faces)

    return boundary


def contact_surface(body, mask=None):
    """Return a field container on a boundary region, i.e. a contact surface, and the
    cells of the solid body.

    Parameters
    ----------
    body : SolidBody or FieldContainer
        A solid body (or any item with a field container ``field``) or a field
        container. The first field of the field container must be a displacement field.
        If its region is a boundary region, the field container is a contact surface.
        Otherwise, a boundary region is created on its region.
    mask : ndarray of bool or None, optional
        A mask of the points of the mesh (default is None). Only the faces on the
        outline of the mesh with all their points in the mask are used. If None, all
        faces on the outline of the mesh are used.

    Returns
    -------
    field : FieldContainer
        A field container with a displacement field on a boundary region.
    cells : ndarray of shape (ncells, npoints_per_cell) or None
        The point-connectivity of the cells of the solid body or None if the region of
        the given field container is a boundary region.

    Notes
    -----
    The displacement field of the contact surface is of the same type as the
    displacement field of the solid body, e.g. a :class:`~felupe.FieldAxisymmetric`.
    Its values are linked to the values of the displacement field of the solid body.

    For an axisymmetric displacement field, the faces on the axis of rotation are
    removed from the boundary region, see :func:`remove_faces_on_axis`. A given field
    container on a boundary region is used as it is.
    """

    field = body if isinstance(body, FieldContainer) else getattr(body, "field", None)

    if not isinstance(field, FieldContainer):
        raise TypeError(
            "A solid body (an item with a field container `field`) or a field "
            f"container is required, got `{type(body).__name__}`."
        )

    displacement = field[0]
    region = displacement.region

    if isinstance(region, RegionBoundary):
        if mask is not None:
            raise ValueError(
                "A mask is only supported for a solid body or for a field container "
                "on the region of a solid body, the given field container is already "
                "created on a boundary region."
            )

        return field, None

    boundary = boundary_region(region, mask=mask)

    # faces on the axis of rotation are located inside the solid of revolution
    if isinstance(displacement, FieldAxisymmetric):
        boundary = remove_faces_on_axis(boundary)

    surface = FieldContainer(
        [
            type(displacement)(
                boundary,
                dim=displacement.dim,
                dtype=displacement.values.dtype,
            )
        ]
    )
    surface.link(field)

    return surface, region.mesh.cells
