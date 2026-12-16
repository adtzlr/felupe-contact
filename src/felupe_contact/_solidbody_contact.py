# SPDX-License-Identifier: GPL-3.0-or-later

import warnings
from functools import cached_property
from types import SimpleNamespace

import numpy as np
from felupe import Field, FieldAxisymmetric, FieldContainer, FieldPlaneStrain
from felupe.assembly._sparsity import SparsityPattern
from felupe.math import cross, det, dot, dya, inv, norm, transpose
from felupe.mechanics import Assemble, Results
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from ._boundary import contact_surface
from ._element import face_element

# the field types which define the out-of-plane behaviour of a contact surface, given
# for the dimension of the mesh of a boundary region. in 2d, a field must state whether
# the out-of-plane direction is a plane strain or an axisymmetric one
FIELD_TYPES = {2: (FieldPlaneStrain, FieldAxisymmetric), 3: (Field,)}


def unit_normals(tangents, orientation=1.0):
    r"""Return the outward unit normal vectors of faces, spanned by their in-plane
    (tangent) vectors.

    Parameters
    ----------
    tangents : ndarray of shape (dim - 1, dim, ...)
        The in-plane vectors of the faces. A face of a three-dimensional mesh is
        spanned by two in-plane vectors, a face (edge) of a two-dimensional mesh by one.
    orientation : float or ndarray of shape (...), optional
        The orientation :math:`\pm 1` of the faces, i.e. the sign which turns the normal
        vectors outwards (default is 1.0).

    Returns
    -------
    ndarray of shape (dim, ...)
        The outward unit normal vectors of the faces.

    Notes
    -----
    The normal vector of a face of a three-dimensional mesh is the cross product
    :math:`\boldsymbol{a}_1 \times \boldsymbol{a}_2` of its two in-plane vectors. The
    normal vector of a face (edge) of a two-dimensional mesh is its in-plane vector,
    rotated by :math:`-90` degrees.
    """

    if len(tangents) == 1:
        (u,) = tangents
        normals = np.stack([u[1], -u[0]]) * orientation
    else:
        normals = cross(*tangents) * orientation

    return normals / norm(normals, axis=0)


def connected_bodies(cells, npoints):
    """Return the labels of the connected bodies for the points of a mesh. Two points
    belong to the same body if they are connected by a path of cells.

    Parameters
    ----------
    cells : ndarray of shape (ncells, npoints_per_cell) or list of ndarray
        The point-connectivity of the cells of a mesh. A list of point-connectivities,
        e.g. of cells with different numbers of points, is also supported.
    npoints : int
        The number of points of the mesh.

    Returns
    -------
    ndarray of shape (npoints,)
        The label of the body of each point of the mesh. Points which are not connected
        to any cell are labelled individually.
    """

    if not isinstance(cells, (list, tuple)):
        cells = [cells]

    # it is sufficient to connect the points of a cell to its first point: this results
    # in the same connected components as a fully-connected cell
    rows = np.concatenate([np.repeat(c[:, 0], c.shape[1] - 1) for c in cells])
    cols = np.concatenate([c[:, 1:].ravel() for c in cells])

    graph = coo_matrix(
        (np.ones(len(rows), dtype=bool), (rows, cols)), shape=(npoints, npoints)
    )

    return connected_components(graph, directed=False, return_labels=True)[1]


def disjoint_cells(cells, cells_primary):
    """Return True if two point-connectivities have no cell in common, e.g. the cells
    of two solid bodies, which may share points (a bonded interface), but no cells.

    Parameters
    ----------
    cells : ndarray of shape (ncells, npoints_per_cell)
        The point-connectivity of the cells of the first solid body.
    cells_primary : ndarray of shape (ncells_primary, npoints_per_cell)
        The point-connectivity of the cells of the second solid body.

    Returns
    -------
    bool
        True if no cell (with the same points, in any order) is in both
        point-connectivities.
    """

    if cells is cells_primary:
        return False

    if cells.shape[1] != cells_primary.shape[1]:
        return True

    # the points of a cell are sorted, i.e. a cell is identified by its set of points
    a = np.unique(np.sort(cells, axis=1), axis=0)
    b = np.unique(np.sort(cells_primary, axis=1), axis=0)

    return len(np.unique(np.concatenate([a, b]), axis=0)) == len(a) + len(b)


def body_labels(cells, npoints, separate=False):
    """Return the labels of the bodies for the points of the secondary and the primary
    surface.

    Parameters
    ----------
    cells : list of ndarray
        The point-connectivities of the cells of the secondary and the primary surface,
        e.g. the cells of their solid bodies.
    npoints : int
        The number of points of the mesh.
    separate : bool, optional
        Flag to label the cells of both surfaces separately (default is False). If
        True, two faces of different surfaces are always located on different bodies,
        even if they share points, e.g. at a bonded interface of two solid bodies. If
        False, the bodies are the connected bodies of the cells of both surfaces.

    Returns
    -------
    labels : ndarray of shape (npoints,)
        The labels of the bodies for the points of the secondary surface.
    labels_primary : ndarray of shape (npoints,)
        The labels of the bodies for the points of the primary surface.
    """

    if not separate:
        labels = connected_bodies(cells, npoints)
        return labels, labels

    labels = connected_bodies(cells[0], npoints)
    labels_primary = connected_bodies(cells[1], npoints) + labels.max() + 1

    return labels, labels_primary


def own_points(points, interface):
    """Return the points of a surface without the points of a bonded interface, which
    are shared by faces of different bodies. All points are returned if all points of
    the surface are located on the interface.

    Parameters
    ----------
    points : ndarray of int
        The points of a surface.
    interface : ndarray of int
        The points which are shared by faces of different bodies.

    Returns
    -------
    ndarray of int
        The points of the surface which are not located on the interface.
    """

    own = np.setdiff1d(points, interface)

    return own if len(own) > 0 else points


def condensed_diagonal(stiffness, ndof, dof, size=2**22):
    r"""Return the diagonal entries of the condensed part of a stiffness matrix with
    mixed fields, given for some of the degrees of freedom of the displacement field.

    Parameters
    ----------
    stiffness : sparse matrix of shape (n, n)
        The stiffness matrix of an item. The first ``ndof`` degrees of freedom belong
        to the displacement field, the others to the dual fields of a mixed-field
        formulation, e.g. the pressure and the volume ratio.
    ndof : int
        The number of degrees of freedom of the displacement field.
    dof : ndarray of int
        The degrees of freedom of the displacement field for which the diagonal
        entries are evaluated.
    size : int, optional
        The maximum number of entries of a dense block of right-hand sides, which are
        solved together (default is ``2**22``).

    Returns
    -------
    ndarray of shape (len(dof),)
        The diagonal entries of :math:`\boldsymbol{K}_{ud}\ \boldsymbol{K}_{dd}^{-1}\
        \boldsymbol{K}_{du}`. These are zero for a stiffness matrix without dual fields
        or with a singular matrix of the dual fields.

    Notes
    -----
    For a mixed-field formulation, e.g. :class:`~felupe.NearlyIncompressible` on
    :class:`~felupe.FieldsMixed`, the volumetric part of the strain energy is only
    coupled through the dual fields and hence it is not contained in the stiffness
    matrix :math:`\boldsymbol{K}_{uu}` of the displacement field. The diagonal entries
    of the statically condensed stiffness matrix are given in Eq.
    :eq:`condensed-diagonal`. The degrees of freedom of the dual fields without a
    (non-zero) stiffness are not condensed.

    ..  math::
        :label: condensed-diagonal

        \operatorname{diag}\left(
            \boldsymbol{K}_{uu} - \boldsymbol{K}_{ud}\ \boldsymbol{K}_{dd}^{-1}\
            \boldsymbol{K}_{du}
        \right)
    """

    dof = np.asarray(dof).ravel()
    values = np.zeros(len(dof))

    if stiffness.shape[0] <= ndof or len(dof) == 0:
        return values

    stiffness = csr_matrix(stiffness)

    # the degrees of freedom of the dual fields with stored (non-zero) stiffness
    Kdd = csr_matrix(stiffness[ndof:, ndof:])
    Kdd.eliminate_zeros()
    dual = np.flatnonzero(np.diff(Kdd.indptr))

    if len(dual) == 0:
        return values

    Kdd = Kdd[dual][:, dual].tocsc()
    Kud = csr_matrix(stiffness[dof][:, ndof + dual])
    Kdu = stiffness[ndof + dual][:, dof].tocsc()

    try:
        lu = splu(Kdd)
    except RuntimeError:
        # a singular matrix of the dual fields is not condensed
        return values

    chunk = max(1, size // len(dual))

    for start in range(0, len(dof), chunk):
        end = min(start + chunk, len(dof))
        X = lu.solve(Kdu[:, start:end].toarray())
        values[start:end] = np.asarray(Kud[start:end].multiply(X.T).sum(axis=1)).ravel()

    return values


def sparse_vector(values, dofs, size, dtype=None):
    """Return a sparse vector, assembled from the vectors of the face-pairs.

    Parameters
    ----------
    values : ndarray of shape (n, npairs)
        The vectors of the face-pairs.
    dofs : ndarray of shape (npairs, n)
        The degrees of freedom of the face-pairs.
    size : int
        The size of the vector.
    dtype : data-type or None, optional
        The data type of the sparse vector. If None, the data type of the values is
        used (default is None).

    Returns
    -------
    scipy.sparse.csr_matrix
        The sparse vector of shape (size, 1).

    Notes
    -----
    The values are summed up into a dense array by :func:`numpy.bincount`, like the
    values of an integral form are summed up into the data array of a sparsity pattern
    by FElupe. This replaces the conversion of all (duplicate) values from the
    coordinate (COO) to the CSR format.
    """

    vector = np.bincount(dofs.T.ravel(), weights=values.ravel(), minlength=size)

    return csr_matrix(vector.reshape(-1, 1), dtype=dtype or values.dtype)


def sparsity_pattern(dofs, size, dim):
    """Return the sparsity pattern of the stiffness matrices of the face-pairs.

    Parameters
    ----------
    dofs : ndarray of shape (npairs, n)
        The degrees of freedom of the face-pairs, numbered point-wise (``dof = point *
        dim + i``).
    size : int
        The number of rows and columns of the matrix.
    dim : int
        The number of the components per point.

    Returns
    -------
    felupe.assembly._sparsity.SparsityPattern
        The sparsity pattern of FElupe.

    Notes
    -----
    The sparsity pattern of FElupe is created for a test and a trial field. Here, the
    face-pairs are the cells and their degrees of freedom are passed like the indices
    ``cai`` of a field, i.e. of shape ``(cell, a, i)`` with the points ``a`` of both
    faces of a face-pair.
    """

    indices = SimpleNamespace(cai=dofs.reshape(len(dofs), -1, dim), shape=(size,))
    field = SimpleNamespace(indices=indices)

    return SparsityPattern(field, field)


def sparse_matrix(values, pattern, dim, dtype=None):
    """Return a sparse matrix, assembled from the stiffness matrices of the face-pairs
    by a sparsity pattern of FElupe.

    Parameters
    ----------
    values : ndarray of shape (n, n, npairs)
        The stiffness matrices of the face-pairs.
    pattern : felupe.assembly._sparsity.SparsityPattern
        The sparsity pattern of the face-pairs, see :func:`sparsity_pattern`.
    dim : int
        The number of the components per point.
    dtype : data-type or None, optional
        The data type of the sparse matrix. If None, the data type of the values is
        used (default is None).

    Returns
    -------
    scipy.sparse.csr_matrix
        The sparse matrix.

    Notes
    -----
    The values are summed up into the data array of the CSR format by
    :func:`numpy.bincount`. This is about twice as fast as the conversion of all
    (duplicate) values from the coordinate (COO) to the CSR format, see the sparsity
    pattern of FElupe.
    """

    n, npairs = values.shape[1:]

    matrix = pattern.assemble(values.reshape(n // dim, dim, n // dim, dim, npairs))

    return matrix.astype(dtype or values.dtype, copy=False)


def pad(values, dofs, dim):
    """Pad the stiffness matrices and the degrees of freedom of face-pairs of different
    sizes to the largest size, e.g. of contact surfaces with different cell types.

    Parameters
    ----------
    values : list of ndarray of shape (n, n, npairs)
        The stiffness matrices of the face-pairs, given for groups of face-pairs.
    dofs : list of ndarray of shape (npairs, n)
        The degrees of freedom of the face-pairs, given for groups of face-pairs and
        numbered point-wise (``dof = point * dim + i``).
    dim : int
        The number of the components per point.

    Returns
    -------
    values : list of ndarray of shape (m, m, npairs)
        The padded stiffness matrices with the largest size ``m`` of all groups.
    dofs : list of ndarray of shape (npairs, m)
        The padded degrees of freedom.

    Notes
    -----
    The rows and columns of the stiffness matrices are filled up with zeros and the
    degrees of freedom are filled up with the degrees of freedom of the first point of a
    face-pair. Hence, the padded entries are summed up into existing entries of the
    sparse matrix and the degrees of freedom are still numbered point-wise.
    """

    size = max(d.shape[1] for d in dofs)

    padded_values, padded_dofs = [], []

    for v, d in zip(values, dofs):
        missing = size - d.shape[1]

        if missing > 0:
            v = np.pad(v, ((0, missing), (0, missing), (0, 0)))
            d = np.concatenate([d, np.tile(d[:, :dim], missing // dim)], axis=1)

        padded_values.append(v)
        padded_dofs.append(d)

    return padded_values, padded_dofs


def contiguous(arrays):
    """Return a dict with C-contiguous arrays.

    Parameters
    ----------
    arrays : dict
        A dict with arrays, e.g. the contact kinematics.

    Returns
    -------
    dict
        A dict with the C-contiguous arrays (copies of the arrays which are not
        contiguous).

    Notes
    -----
    The arrays of the face-pairs in contact are selected from the candidate face-pairs
    of the contact search by advanced indexing of their last axis. This results in
    arrays which are not contiguous in memory, which slows down the contractions by
    :func:`numpy.einsum` significantly.
    """

    return {key: np.ascontiguousarray(value) for key, value in arrays.items()}


def copy_statevars(statevars):
    """Return a copy of the state variables of a contact.

    Parameters
    ----------
    statevars : dict or None
        The state variables of a contact, given as arrays or as lists of arrays (one
        per surface pair), e.g. the deformed coordinates ``points`` of the mesh and the
        lists ``face`` and ``coordinates`` with the anchors of the friction or the list
        ``material`` with the state variables of the material model at the integration
        points of the contact surfaces of a Nitsche contact. None is returned for a
        contact without state variables.

    Returns
    -------
    dict or None
        A copy of the state variables.
    """

    if statevars is None:
        return None

    return {
        key: [array.copy() for array in value]
        if isinstance(value, list)
        else value.copy()
        for key, value in statevars.items()
    }


def closest_point_projection(points, vertices, element, maxiter=12, tol=1e-10):
    r"""Return the natural element coordinates of the closest-point projections of
    points onto the faces of a surface.

    Parameters
    ----------
    points : ndarray of shape (dim, npairs)
        The coordinates of the points to be projected.
    vertices : ndarray of shape (npoints_per_face, dim, npairs)
        The coordinates of the points of the faces.
    element : BatchedElement
        The element formulation of the faces.
    maxiter : int, optional
        The maximum number of local Newton iterations (default is 12).
    tol : float, optional
        The tolerance for the local Newton iterations (default is 1e-10).

    Returns
    -------
    coordinates : ndarray of shape (dim - 1, npairs)
        The natural element coordinates of the projected points.
    converged : ndarray of shape (npairs,)
        A mask with the pairs for which the projection converged.

    Notes
    -----
    The projection minimizes the squared distance between a point and a face, see Eq.
    :eq:`closest-point`.

    ..  math::
        :label: closest-point

        f(\boldsymbol{\xi}) = \frac{1}{2} \left(
            \boldsymbol{x} - \hat{\boldsymbol{x}}(\boldsymbol{\xi})
        \right) \cdot \left(
            \boldsymbol{x} - \hat{\boldsymbol{x}}(\boldsymbol{\xi})
        \right) \rightarrow \min

    The stationary condition is the orthogonality of the distance vector and the
    tangent vectors
    :math:`\boldsymbol{a}_\alpha = \partial \hat{\boldsymbol{x}} / \partial \xi^\alpha`.
    The Hessian :math:`a_{\alpha\beta} - \boldsymbol{d} \cdot \hat{\boldsymbol{x}},
    _{\alpha\beta}` of the objective function is not positive definite if a point is
    located far away from a face. In this case, the Gauss-Newton approximation
    :math:`a_{\alpha\beta}` is used instead, which is always positive definite. This
    ensures a descent direction and hence a robust iteration for all pairs.

    Only the pairs which are not converged yet are iterated (active set), i.e. a few
    slowly converging pairs don't keep all other pairs in the iteration. The shape
    functions and their derivatives are evaluated at once by
    :meth:`BatchedElement.evaluate() <felupe_contact._element.BatchedElement.evaluate>`.
    """

    coordinates = np.repeat(element.center[:, None], points.shape[-1], axis=1)
    dcoordinates = np.zeros_like(coordinates)

    # the pairs which are not converged yet
    active = np.arange(points.shape[-1])

    for _ in range(maxiter):
        if len(active) == 0:
            break

        h, dhdr, d2hdrdr = element.evaluate(coordinates[:, active])
        vertices_active = vertices[..., active]

        x = np.einsum("ap,aip->ip", h, vertices_active)
        a = np.einsum("aJp,aip->Jip", dhdr, vertices_active)
        dadr = np.einsum("aJKp,aip->JKip", d2hdrdr, vertices_active)
        d = points[:, active] - x

        # negative gradient of the objective function
        fun = dot(a, d, mode=(2, 1))

        # hessian of the objective function and its Gauss-Newton approximation
        metric = dot(a, transpose(a))
        hessian = metric - np.einsum("JKip,ip->JKp", dadr, d)

        # use the Gauss-Newton approximation if the hessian is not positive definite
        definite = (det(hessian) > 0) & (hessian[0, 0] > 0)
        hessian = np.where(definite, hessian, metric)

        # the determinant of a singular system is regularized, the affected pairs are
        # filtered out by the convergence-check
        determinant = det(hessian)
        np.copyto(determinant, 1.0, where=np.abs(determinant) < np.finfo(float).tiny)

        step = dot(inv(hessian, determinant=determinant), fun, mode=(2, 1))

        # limit the step size (trust region) and the range of the natural element
        # coordinates: only projections inside (or close to) a face are used, i.e.
        # the reference domain of a face is extended by a factor of two
        np.clip(step, -1.0, 1.0, out=step)
        coordinates[:, active] = element.clip(coordinates[:, active] + step, 2.0)
        dcoordinates[:, active] = step

        active = active[np.any(np.abs(step) >= tol, axis=0)]

    return coordinates, np.all(np.abs(dcoordinates) < np.sqrt(tol), axis=0)


class ContactSurfacePair:
    """A pair of a secondary (slave) and a primary (master) contact surface with
    methods to evaluate the contact kinematics and to assemble the sparse contact
    vector and matrix contributions.

    Parameters
    ----------
    field : FieldContainer
        A field container with a displacement field, created on a boundary region. The
        weak form of the contact is integrated on the faces of this secondary surface.
    field_primary : FieldContainer
        A field container with a displacement field, created on a boundary region. The
        integration points of the secondary surface are projected on the faces of this
        primary surface. The meshes of both boundary regions may be of different cell
        types, but they must be of the same dimension.
    weight : float, optional
        A scale factor for the contributions of this surface pair (default is 1.0).
    cells : list of ndarray of shape (ncells, npoints_per_cell) or None, optional
        The point-connectivities of the cells of the solid bodies, which are used to
        identify the connected bodies of the mesh (default is None). If None, the cells
        of both boundary regions are used.
    separate : bool, optional
        Flag to label the cells of both surfaces separately, i.e. the faces of the two
        solid bodies are always located on different bodies, even if they share points
        (default is False), see :func:`body_labels`.
    labels : tuple of ndarray or None, optional
        The labels of the bodies for the points of the secondary and the primary surface
        (default is None). If given, ``cells`` and ``separate`` are not used. This is
        used for the second pass of a two-pass contact, which takes the exchanged labels
        of the first pass.

    Notes
    -----
    This class is used internally by :class:`~felupe_contact.SolidBodyContact`.

    A *face* of a boundary region of a three-dimensional mesh is a surface and a face of
    a two-dimensional mesh is an edge. All quantities are formulated for both cases:
    a face is spanned by ``dim - 1`` natural element coordinates, i.e. the metric and
    the curvature of a face are of shape ``(dim - 1, dim - 1)``.

    All arrays are evaluated in the array-layout of FElupe: the axes of the shape
    functions ``a``, of the components ``i`` and of the natural element coordinates
    ``J`` are the leading axes and the batch-axes are the trailing axes. Hence the
    quantities of the face-pairs ``p`` are given as ``h_ap``, ``n_ip`` or ``a_Jip``.
    This is the layout of the elements and of the functions of :mod:`felupe.math`, it
    broadcasts the scalar-valued quantities of the face-pairs without a reshape and it
    is faster than a layout with leading batch-axes.
    """

    def __init__(
        self, field, field_primary, weight=1.0, cells=None, separate=False, labels=None
    ):
        self.field = field
        self.field_primary = field_primary
        self.weight = weight

        for f in [field, field_primary]:
            if not hasattr(f.region, "normals"):
                raise TypeError(
                    "A field on a boundary region is required, e.g. created on a "
                    "`RegionHexahedronBoundary` or on a `RegionQuadBoundary`."
                )

        region = self.field.region
        region_primary = self.field_primary.region

        self.dim = region.mesh.dim

        if self.dim not in FIELD_TYPES:
            raise NotImplementedError(
                f"Only two- and three-dimensional meshes are supported, got a "
                f"{self.dim}d mesh."
            )

        # the faces of both contact surfaces may be of different cell types, e.g. the
        # quads of a mesh of hexahedrons and the triangles of a mesh of tetrahedrons,
        # because the element formulations of the faces of both surfaces are evaluated
        # independently. only the dimension of both meshes must be equal
        if region_primary.mesh.dim != self.dim:
            raise TypeError(
                "The meshes of both boundary regions must be of the same dimension, "
                f"got {self.dim}d and {region_primary.mesh.dim}d."
            )

        # in 2d, the out-of-plane behaviour must be defined by the type of the field
        types = FIELD_TYPES[self.dim]
        names = " or ".join([f"`{t.__name__}`" for t in types])

        for f in [field[0], field_primary[0]]:
            if type(f) not in types:
                raise TypeError(
                    f"A field of type {names} is required for a boundary region of a "
                    f"{self.dim}d mesh, got `{type(f).__name__}`."
                )

        if type(field[0]) is not type(field_primary[0]):
            raise TypeError(
                "The displacement fields of both contact surfaces must be of the same "
                f"type, got `{type(field[0]).__name__}` and "
                f"`{type(field_primary[0]).__name__}`."
            )

        # the element formulation of the faces of a boundary region and the indices of
        # the points of a face within the points of a cell of the boundary region
        self.element, index = face_element(region)
        self.element_primary = face_element(region_primary)[0]

        self.cells_faces = region.mesh.cells_faces
        self.cells_faces_primary = region_primary.mesh.cells_faces

        # the shape functions of the faces of the secondary surface, evaluated at the
        # integration points. these are the shape functions of the points of a face of
        # the boundary region and their values are equal for all cells
        self.h = np.ascontiguousarray(region.h[index, :, 0])

        # a field with the deformed coordinates of the points of the mesh, which are
        # interpolated at the integration points of the faces of the secondary surface
        self.deformed = Field(region, dim=self.dim, values=region.mesh.points)

        # differential length (2d) or area (3d) of the faces of the secondary surface
        # in the reference configuration, the weights of the quadrature scheme are
        # already included
        self.dV = region.dV
        self.ncells = self.dV.shape[1]
        self.ncells_primary = len(self.cells_faces_primary)

        # the differential area on which the contact potential is integrated. for an
        # axisymmetric field, this is the area of the surface of revolution
        self.dA = self._init_area(field[0])
        self.dA_primary = self._init_area(field_primary[0])

        # the orientation of the points of the faces of a boundary region is not
        # necessarily aligned with the outward unit normal vectors of the region
        self.orientation = self._init_orientation(region, self.element)
        self.orientation_primary = self._init_orientation(
            region_primary, self.element_primary
        )

        # characteristic size of the faces of both surfaces, i.e. the edge length of a
        # face of a three-dimensional mesh and the length of a face (edge) in 2d. the
        # area of a triangle is half of the area of a quad with the same edge lengths
        self.size = min(
            [
                (r.dV.sum(axis=0).mean() * (2 if e.simplex else 1))
                ** (1 / (self.dim - 1))
                for r, e in [
                    (region, self.element),
                    (region_primary, self.element_primary),
                ]
            ]
        )

        # the connected bodies of the mesh: two faces which belong to the same body
        # are never in contact, unless self-contact is considered. the cells of the
        # boundary regions are not sufficient for a body with an enclosed cavity: the
        # cells at the surface of the cavity and at the outer surface are disconnected
        # if the wall is thicker than two cells
        if cells is None:
            cells = [region.mesh.cells, region_primary.mesh.cells]

        self.npoints_mesh = region.mesh.npoints

        # the labels of the bodies for the points of both surfaces. two solid bodies
        # may be labelled separately, i.e. they are different bodies, even if they share
        # points, e.g. at a bonded interface of a rubber-metal part, see body_labels()
        if labels is None:
            labels = body_labels(cells, self.npoints_mesh, separate=separate)

        self.labels = labels
        labels, labels_primary = labels

        self.body = labels[self.cells_faces[:, 0]]
        self.body_primary = labels_primary[self.cells_faces_primary[:, 0]]

        # the points which are shared by faces of different bodies, e.g. the points of
        # a bonded interface. the faces at such an interface are neighbours and never in
        # contact, like the neighbours of a face for self-contact. the stiffness of
        # these points contains the stiffness of both bodies, i.e. they are not used to
        # estimate the stiffness of a surface
        shared = np.intersect1d(self.cells_faces, self.cells_faces_primary)
        self.interface = shared[labels[shared] != labels_primary[shared]]
        self.shared = len(self.interface) > 0

        # the body of each integration point of the secondary surface. the integration
        # points are ordered by their quadrature point first, i.e. point = q * ncells + c
        self.body_points = np.tile(self.body, self.dV.shape[0])

        self.points = np.unique(self.cells_faces)
        self.points_primary = np.unique(self.cells_faces_primary)

        self.area = self.dA.sum()
        self.area_primary = self.dA_primary.sum()

        self.dof = self.field[0].indices.dof
        self.ndof = self.field[0].indices.shape[0]

        # the number of the degrees of freedom of a face, i.e. the components "i" of
        # the displacements of its points "a"
        self.nvars = self.cells_faces.shape[1] * self.dim
        self.nvars_primary = self.cells_faces_primary.shape[1] * self.dim

        # the face of the primary surface of the previous evaluation, which is used to
        # stabilize the face-assignment of the integration points
        self.face = np.full(self.dV.size, -1)

    @staticmethod
    def _init_area(field):
        """Return the differential area on which the contact potential of a surface is
        integrated.

        Parameters
        ----------
        field : Field
            A displacement field, created on a boundary region.

        Returns
        -------
        ndarray of shape (nquadraturepoints, ncells)
            The differential area of the faces of the surface.

        Notes
        -----
        For an axisymmetric field, the faces of a boundary region are the generators of
        the surfaces of revolution, hence the differential area of a face is the product
        of its differential length and the circumference :math:`2 \\pi R` of the circle
        at its radial coordinate :math:`R`. In all other cases, the differential area of
        a face is the differential area (3d) or length (2d) of the boundary region.
        """

        if isinstance(field, FieldAxisymmetric):
            return 2 * np.pi * field.radius * field.region.dV

        return field.region.dV

    def _init_orientation(self, region, element):
        "Return the orientation of the faces w.r.t. the outward unit normal vectors."

        vertices = self.vertices(region.mesh.points, region.mesh.cells_faces)
        normals = unit_normals(self.tangents(vertices, element))

        # the outward unit normal vectors of the boundary region, evaluated as the mean
        # of all quadrature points of each face, define the orientation of a face. the
        # normal vectors of a boundary region with `ensure_3d=True` are padded with a
        # zero out-of-plane component
        reference = region.normals[: self.dim].mean(axis=1)

        return np.sign(dot(normals, reference, mode=(1, 1)))

    @staticmethod
    def vertices(x, cells_faces):
        """Return the coordinates of the points of faces.

        Parameters
        ----------
        x : ndarray of shape (npoints, dim)
            The coordinates of all points of the mesh.
        cells_faces : ndarray of shape (ncells, npoints_per_face)
            The point-connectivity of the faces.

        Returns
        -------
        ndarray of shape (npoints_per_face, dim, ncells)
            The coordinates of the points of the faces.
        """

        return np.ascontiguousarray(x[cells_faces].transpose(1, 2, 0))

    @staticmethod
    def tangents(vertices, element, coordinates=None):
        """Return the in-plane (tangent) vectors of faces, evaluated at the given
        natural element coordinates.

        Parameters
        ----------
        vertices : ndarray of shape (npoints_per_face, dim, ncells)
            The coordinates of the points of the faces.
        element : BatchedElement
            The element formulation of the faces.
        coordinates : ndarray of shape (dim - 1, ncells) or None, optional
            The natural element coordinates at which the in-plane vectors are evaluated
            (default is None). If None, the center of a face is used, see
            :attr:`BatchedElement.center <felupe_contact._element.BatchedElement>`.

        Returns
        -------
        ndarray of shape (dim - 1, dim, ncells)
            The in-plane vectors of the faces.
        """

        if coordinates is None:
            coordinates = np.repeat(element.center[:, None], vertices.shape[-1], axis=1)

        return np.einsum("aJp,aip->Jip", element.gradient(coordinates), vertices)

    def normals(self, x):
        """Return the outward unit normal vectors of the faces of the secondary
        surface, evaluated at the deformed coordinates of their points.

        Parameters
        ----------
        x : ndarray of shape (npoints, dim)
            The deformed coordinates of all points of the mesh.

        Returns
        -------
        ndarray of shape (dim, ncells)
            The outward unit normal vectors of the faces.
        """

        vertices = self.vertices(x, self.cells_faces)
        tangents = self.tangents(vertices, self.element)

        return unit_normals(tangents, self.orientation)

    @cached_property
    def nneighbours(self):
        """The maximum number of faces of the primary surface which share at least one
        point with a face of the secondary surface (including the face itself, if both
        surfaces overlap). These faces are never in contact, but they occupy the
        candidates of a tree-query for self-contact."""

        def incidence(cells_faces):
            nfaces, npoints_per_face = cells_faces.shape
            rows = np.repeat(np.arange(nfaces), npoints_per_face)
            return csr_matrix(
                (np.ones(rows.size), (rows, cells_faces.ravel())),
                shape=(nfaces, self.npoints_mesh),
            )

        shared = incidence(self.cells_faces) @ incidence(self.cells_faces_primary).T

        return int(np.diff(shared.indptr).max())

    def bounds(self, vertices, extent):
        r"""Return the bounds of the faces of the primary surface, which are used by
        the contact search to discard face-pairs before the closest-point projection.

        Parameters
        ----------
        vertices : ndarray of shape (npoints_per_face, dim, ncells_primary)
            The deformed coordinates of the points of the faces of the primary surface.
        extent : float
            The extent of the reference domain of a face w.r.t. its center, i.e. the
            range of valid projections is ``[-extent, extent]`` for a quad or a line,
            see :meth:`BatchedElement.inside()
            <felupe_contact._element.BatchedElement.inside>`.

        Returns
        -------
        dict
            A dict with the center :math:`\boldsymbol{c}` and the outward unit normal
            vector :math:`\boldsymbol{n}_c` at the center of a face (the center of the
            reference domain of the face), the radius of a sphere around the center,
            the upper and the lower height of a face w.r.t. the tangent plane at its
            center, the minimum and the maximum coordinates (bounding box) and the
            maximum angle between the outward unit normal vectors of a face and the
            normal vector at its center.

        Notes
        -----
        A face on the extended range of its natural element coordinates is given by the
        control points of a Bézier patch and it is located within their convex hull,
        see :meth:`~felupe_contact._element.BatchedElement.control_net`. Hence, the
        radius, the heights and the bounding box are rigorous bounds of a face. The
        maximum angle of the normal vectors is sampled on a grid of natural element
        coordinates, which includes the corners of the extended range, and it is
        enlarged by a safety factor of 1.25. The sampled angle is exact for faces with
        linear (unnormalized) normal vectors, i.e. for bilinear quads, for linear
        triangles and for linear and quadratic lines (edges). The angle of a strongly
        curved (bent) face, which is 90 degrees or more, is replaced by 180 degrees,
        i.e. it is not bounded.
        """

        element = self.element_primary

        h, dhdr, _ = element.evaluate(element.center[:, None])
        center = np.einsum("a,aip->ip", h[:, 0], vertices)
        tangents = np.einsum("aJ,aip->Jip", dhdr[..., 0], vertices)
        normal = unit_normals(tangents, self.orientation_primary)

        control = np.einsum("ja,aip->jip", element.control_net(extent), vertices)
        offset = control - center
        height = np.einsum("jip,ip->jp", offset, normal)

        samples = element.samples(extent, refinement=2)
        tangents = np.einsum("aJs,aip->Jisp", element.gradient(samples), vertices)
        normals = unit_normals(tangents, self.orientation_primary)
        cosine = np.einsum("isp,ip->sp", normals, normal).min(axis=0)

        # the angle is not bounded if the normal vectors are turned by 90 degrees or
        # more, i.e. no face-pair is discarded by the opposition of the normal vectors
        angle = 1.25 * np.arccos(np.clip(cosine, -1.0, 1.0))
        angle[angle >= np.pi / 2] = np.pi

        return {
            "center": center,
            "normal": normal,
            "radius": norm(offset, axis=1).max(axis=0),
            "upper": height.max(axis=0),
            "lower": height.min(axis=0),
            "min": control.min(axis=0),
            "max": control.max(axis=0),
            "angle": angle,
        }

    def candidates(
        self, points, bounds, max_distance, candidates, self_contact, workers
    ):
        r"""Return the candidate face-pairs of the broad-phase contact search.

        Parameters
        ----------
        points : ndarray of shape (dim, npoints)
            The deformed coordinates of the integration points of the secondary surface.
        bounds : dict
            The bounds of the faces of the primary surface, see :meth:`bounds`.
        max_distance : float
            The maximum distance between an integration point and a face of the primary
            surface which is considered by the contact search.
        candidates : int
            The number of candidate faces of the primary surface per integration point.
        self_contact : bool
            Flag to consider face-pairs which belong to the same body of the mesh.
        workers : int
            The number of workers used for the tree-query.

        Returns
        -------
        point : ndarray of shape (npairs,)
            The integration points of the candidate face-pairs.
        face : ndarray of shape (npairs,)
            The faces of the primary surface of the candidate face-pairs.

        Notes
        -----
        The nearest faces of the primary surface are found by a tree-query on the face
        centers. The tree-query is carried out per body of the primary surface, where
        the faces of the own body of an integration point are skipped. Otherwise the
        faces of the own body, which are always the closest ones, would occupy the
        candidates of a query and hide the faces of the other bodies. This is essential
        if the contact surfaces are not restricted to the region of interest, e.g. if
        all faces on the outline of a mesh are used.

        Only the integration points within the bounding box of a body, enlarged by the
        maximum distance, are queried, i.e. the effort of the contact search does not
        grow quadratically with the number of bodies. For self-contact, the faces which
        share a point with the face of an integration point (its neighbours) occupy
        candidates of the query. Hence, their (maximum) number is added to the number of
        candidates.

        The face of the previous evaluation is always a candidate (hysteresis). An
        integration point is kept on its face, even if the face is not among the
        nearest faces of the tree-query.
        """

        npoints = points.shape[-1]
        nfaces = self.ncells_primary
        reach = bounds["radius"] + max_distance

        if self_contact:
            groups = [
                (np.arange(npoints), np.arange(nfaces), candidates + self.nneighbours)
            ]
        else:
            groups = []
            for body in np.unique(self.body_primary):
                cols = np.flatnonzero(self.body_primary == body)
                rows = np.flatnonzero(self.body_points != body)

                # the bounding box of the faces of the body, enlarged by the distance
                lower = bounds["min"][:, cols].min(axis=1) - max_distance
                upper = bounds["max"][:, cols].max(axis=1) + max_distance

                x = points[:, rows].T
                rows = rows[np.all((x >= lower) & (x <= upper), axis=1)]

                # the neighbours of faces of other bodies which share points with
                # the face of an integration point occupy candidates of the query
                k = candidates + self.nneighbours if self.shared else candidates
                groups.append((rows, cols, k))

        # the faces of the previous evaluation
        previous = np.flatnonzero(self.face >= 0)
        point, face = [previous], [self.face[previous]]

        for rows, cols, k in groups:
            if len(rows) == 0:
                continue

            k = min(k, len(cols))
            tree = cKDTree(bounds["center"][:, cols].T)
            distance, nearest = tree.query(
                points[:, rows].T,
                k=k,
                distance_upper_bound=reach[cols].max() * (1 + 1e-9),
                workers=workers,
            )

            # missing neighbours are returned with an index which equals the number of
            # the faces of the tree and an infinite distance
            distance = distance.reshape(len(rows), k)
            nearest = nearest.reshape(len(rows), k)
            found = nearest < len(cols)
            nearest = cols[np.where(found, nearest, 0)]

            # discard pairs which are too far away
            mask = found & (distance <= reach[nearest])

            point.append(np.broadcast_to(rows[:, None], mask.shape)[mask])
            face.append(nearest[mask])

        # a face of the previous evaluation may be found twice, which is harmless: the
        # duplicate face-pairs are equal and only one of them is selected
        return np.concatenate(point), np.concatenate(face)

    def discard(
        self, point, face, points, bounds, normals, max_distance, facing, max_gap=0.0
    ):
        r"""Return the candidate face-pairs which are able to touch, i.e. discard the
        face-pairs for which the contact search would not find a valid projection.

        Parameters
        ----------
        point : ndarray of shape (npairs,)
            The integration points of the candidate face-pairs.
        face : ndarray of shape (npairs,)
            The faces of the primary surface of the candidate face-pairs.
        points : ndarray of shape (dim, npoints)
            The deformed coordinates of the integration points of the secondary surface.
        bounds : dict
            The bounds of the faces of the primary surface, see :meth:`bounds`.
        normals : ndarray of shape (dim, ncells)
            The outward unit normal vectors of the faces of the secondary surface.
        max_distance : float
            The maximum distance between an integration point and a face of the primary
            surface which is considered by the contact search.
        facing : float
            The minimum opposition of the outward unit normal vectors of a face-pair.
        max_gap : float, optional
            The maximum (positive) gap of a valid projection (default is 0.0), i.e. the
            integration points in front of a face are considered up to this distance.

        Returns
        -------
        point : ndarray
            The integration points of the remaining face-pairs.
        face : ndarray
            The faces of the primary surface of the remaining face-pairs.

        Notes
        -----
        A valid projection :math:`\bar{\boldsymbol{x}}` of an integration point
        :math:`\boldsymbol{x} = \bar{\boldsymbol{x}} + g\ \boldsymbol{n}` is located on
        the (extended) face with a gap :math:`-g_{max} < g < g_{open}`, where the
        maximum positive gap :math:`g_{open}` (``max_gap``) is zero for a penalty
        contact. The heights :math:`h_{min} \le (\bar{\boldsymbol{x}} -
        \boldsymbol{c}) \cdot \boldsymbol{n}_c \le h_{max}` of a face w.r.t. the tangent
        plane at its center and the maximum angle :math:`\theta` between its normal
        vectors and the normal vector at its center are known, see :meth:`bounds`.
        Hence, the height of a valid integration point is bounded, see Eq.
        :eq:`contact-height`.

        ..  math::
            :label: contact-height

            h_{min} - g_{max} \le
                (\boldsymbol{x} - \boldsymbol{c}) \cdot \boldsymbol{n}_c
            \le h_{max} + g_{open} \quad \text{if} \quad \theta < \frac{\pi}{2}

        Its in-plane distance to the center is bounded by the radius :math:`r` of the
        face and the in-plane component of the gap vector,
        :math:`r + \max(g_{max}, g_{open}) \sin(\theta)`. The outward unit normal vector
        of the face of
        the integration point must be opposed to the normal vector at the projection,
        i.e. the angle between this normal vector and :math:`\boldsymbol{n}_c` must be
        greater than :math:`\arccos(-facing) - \theta`.

        These criteria are rigorous (up to the sampled angle) and cheap. They discard
        most of the candidate face-pairs of the tree-query, e.g. the faces of bodies
        which are close to but not in contact with each other, without an expensive
        closest-point projection.
        """

        center, normal = bounds["center"], bounds["normal"]
        radius, angle = bounds["radius"], bounds["angle"]

        # the limits per face. a tolerance is added for the converged projections. the
        # bounds of the height and of the in-plane distance are only valid if the
        # normal vectors of a face are not turned by 90 degrees or more w.r.t. the
        # normal vector at its center
        tolerance = 1e-3 * radius
        bent = angle >= np.pi / 2

        upper = np.where(bent, np.inf, bounds["upper"] + max_gap + tolerance)
        lower = np.where(bent, -np.inf, bounds["lower"] - max_distance - tolerance)
        inplane = np.where(
            bent, np.inf, radius + max(max_distance, max_gap) * np.sin(angle)
        )
        inplane += tolerance

        # the outward unit normal vectors of the faces must be able to be opposed
        limit = np.arccos(np.clip(-facing, -1.0, 1.0)) - angle
        opposition = np.where(limit > 0, np.cos(limit), np.inf)

        # the criteria are evaluated one after another on the remaining face-pairs,
        # starting with the cheapest and most selective one: the height
        n = normal[:, face]
        offset = np.einsum("ip,ip->p", center, normal)[face]
        height = np.einsum("ip,ip->p", points[:, point], n) - offset

        keep = (height <= upper[face]) & (height >= lower[face])
        point, face, n, height = point[keep], face[keep], n[:, keep], height[keep]

        opposed = np.einsum("ip,ip->p", normals[:, point % self.ncells], n)
        keep = opposed < opposition[face]
        point, face, height = point[keep], face[keep], height[keep]

        d = points[:, point] - center[:, face]
        keep = np.einsum("ip,ip->p", d, d) - height**2 <= inplane[face] ** 2

        return point[keep], face[keep]

    def kinematics(
        self,
        x,
        max_distance,
        candidates,
        tolerance,
        facing,
        self_contact,
        workers=1,
        max_gap=0.0,
        x_converged=None,
    ):
        r"""Return the contact kinematics, evaluated at the integration points of the
        faces of the secondary surface.

        Parameters
        ----------
        x : ndarray of shape (npoints, dim)
            The deformed coordinates of all points of the mesh.
        max_distance : float
            The maximum distance between an integration point and a face of the primary
            surface which is considered by the contact search.
        candidates : int
            The number of candidate faces of the primary surface per integration point
            of the secondary surface.
        tolerance : float
            The tolerance for the natural element coordinates of the projected points.
            A projection is only valid if the coordinates are within
            ``[-1 - tolerance, 1 + tolerance]`` for a quad or a line, or within the
            triangle, which is extended by the factor ``1 + tolerance`` w.r.t. its
            center, see :meth:`BatchedElement.inside()
            <felupe_contact._element.BatchedElement.inside>`.
        facing : float
            The minimum opposition of the outward unit normal vectors of a face-pair. A
            projection is only valid if
            :math:`\boldsymbol{n} \cdot \boldsymbol{n}_{primary} < -facing`.
        self_contact : bool
            Flag to consider face-pairs which belong to the same body of the mesh.
        workers : int, optional
            The number of workers used for the tree-query (default is 1).
        max_gap : float, optional
            The maximum (positive) gap of a valid projection (default is 0.0). A
            penalty contact only considers penetrating integration points, a Nitsche
            contact also integration points in front of the primary surface, see
            :class:`~felupe_contact.SolidBodyContactNitsche`.
        x_converged : ndarray of shape (npoints, dim) or None, optional
            The deformed coordinates of all points of the mesh of the last converged
            state (default is None). If given, a face-pair is only valid if the
            integration point was located in front of the face or penetrated it by less
            than ``max_distance`` in the last converged state (crossing criterion), and
            the maximum penetration of the current state is enlarged by the relative
            motion of the points since the last converged state. If None, the maximum
            penetration is ``max_distance`` and the crossing criterion is not applied.

        Returns
        -------
        dict or None
            A dict with the contact kinematics of the active integration points, i.e.
            the integration points ``point``, the faces of the primary surface
            ``face``, the deformed coordinates of the integration points ``points``,
            the natural element coordinates of their projections ``coordinates``, the
            gaps, the outward unit normal vectors and the tangent vectors, the metric
            and the curvature of the primary surface and the shape functions ``h`` and
            their gradients ``dhdr`` of the primary surface at the projections. None
            is returned if no integration point is in contact.

        Notes
        -----
        The contact search is carried out in three phases:

        1.  The broad phase finds the nearest faces of the primary surface by a
            tree-query, see :meth:`candidates`.
        2.  Cheap and rigorous criteria discard the face-pairs which are not able to
            touch, see :meth:`discard`.
        3.  The narrow phase projects the integration points on the remaining faces,
            see :func:`closest_point_projection`, and checks the validity of the
            projections.

        A face-pair which is detected as a deeply penetrated one is not necessarily in
        contact: two opposed faces which are not able to touch, e.g. the free outer face
        of the secondary body and the back face of the primary body, are always located
        behind each other. A penetrating integration point must have crossed the face
        since the last converged state, i.e. its gap :math:`g_n` w.r.t. the face (at
        the natural element coordinates of the current projection) of the last
        converged state :math:`\boldsymbol{x}_n` is limited by the maximum distance,
        see Eq. :eq:`contact-crossing`.

        ..  math::
            :label: contact-crossing

            g_n > -g_{max}

        Within an increment, the relative normal motion of an integration point and a
        face is bounded by twice the maximum displacement :math:`\Delta x =
        \max |\boldsymbol{x} - \boldsymbol{x}_n|` of the points of both contact
        surfaces since the last converged state. Hence, the maximum penetration of the
        current state is :math:`g_{max} + 2\ \Delta x`. A large increment, e.g. the
        first iteration of a displacement-controlled body which moves rigidly by the
        whole increment, is detected without a large maximum distance, while the
        opposed faces which are not able to touch are discarded by the crossing
        criterion.
        """

        # the maximum penetration of the current state. with the deformed coordinates
        # of the last converged state, it is enlarged by the relative motion of the
        # integration points and the faces within the increment
        depth = max_distance
        points_converged = None

        if x_converged is not None:
            moved = np.union1d(self.points, self.points_primary)
            increment = norm(x[moved] - x_converged[moved], axis=1).max(initial=0.0)
            depth = max_distance + 2 * increment

            self.deformed.values = x_converged
            points_converged = self.deformed.interpolate().reshape(self.dim, -1)
            vertices_converged = self.vertices(x_converged, self.cells_faces_primary)

        # deformed coordinates of the integration points of the secondary surface
        self.deformed.values = x
        points = self.deformed.interpolate().reshape(self.dim, -1)

        # deformed coordinates of the points of the faces of the primary surface and
        # their bounds on the range of (released) valid projections
        vertices = self.vertices(x, self.cells_faces_primary)
        bounds = self.bounds(vertices, extent=1 + 2 * tolerance)
        normals = self.normals(x)

        # broad-phase contact search. the tree-query covers integration points behind
        # (penetration) and in front of the faces (positive gap)
        point, face = self.candidates(
            points,
            bounds,
            max(depth, max_gap),
            candidates,
            self_contact,
            workers,
        )
        point, face = self.discard(
            point, face, points, bounds, normals, depth, facing, max_gap
        )

        cell = point % self.ncells

        # faces which share at least one point are neighbours and must not be in
        # contact. this also removes the projections of a face on itself, which occur
        # if the masks of both boundary regions are overlapping. neighbours belong to
        # the same body, i.e. they are already skipped without self-contact, unless two
        # solid bodies share points, e.g. at a bonded interface
        if self_contact or self.shared:
            neighbour = np.any(
                self.cells_faces[cell][:, :, None]
                == self.cells_faces_primary[face][:, None, :],
                axis=(1, 2),
            )
            point, face, cell = point[~neighbour], face[~neighbour], cell[~neighbour]

        # no integration point is in contact, i.e. no face is assigned for the next
        # evaluation (like for the integration points which are not in contact below)
        if len(point) == 0:
            self.face[:] = -1
            return None

        # narrow-phase contact search: closest-point projection
        vertices_face = vertices[..., face]
        coordinates, converged = closest_point_projection(
            points[:, point], vertices_face, self.element_primary
        )

        h, dhdr, d2hdrdr = self.element_primary.evaluate(coordinates)

        xp = np.einsum("ap,aip->ip", h, vertices_face)
        a = np.einsum("aJp,aip->Jip", dhdr, vertices_face)
        dadr = np.einsum("aJKp,aip->JKip", d2hdrdr, vertices_face)

        normal = unit_normals(a, self.orientation_primary[face])

        d = points[:, point] - xp
        gap = dot(d, normal, mode=(1, 1))

        # the metric and the curvature of the primary surface. the modified metric
        # H = a - g * kappa is positive definite as long as the penetration is smaller
        # than the radius of curvature of the primary surface. only in this case, the
        # projection is a (local) minimum of the distance
        metric = dot(a, transpose(a))
        curvature = np.einsum("JKip,ip->JKp", dadr, normal)

        H = metric - gap * curvature
        minimum = (det(H) > 0) & (H[0, 0] > 0)

        # crossing criterion: an integration point must have been located in front of
        # the face (or penetrated it by less than the maximum distance) in the last
        # converged state. the face of the last converged state is evaluated at the
        # natural element coordinates of the current projection
        crossed = True
        if points_converged is not None:
            vertices_face_converged = vertices_converged[..., face]
            xn = np.einsum("ap,aip->ip", h, vertices_face_converged)
            an = np.einsum("aJp,aip->Jip", dhdr, vertices_face_converged)
            normal_converged = unit_normals(an, self.orientation_primary[face])
            gap_converged = dot(
                points_converged[:, point] - xn, normal_converged, mode=(1, 1)
            )
            crossed = gap_converged > -max_distance

        # two faces are only able to touch each other if their outward unit normal
        # vectors are opposed. without this criterion, a face detects another face,
        # which is located around a corner, as a valid contact partner. this occurs if
        # the contact surfaces are not restricted to the region of interest, e.g. if
        # all faces on the outline of a mesh are used
        opposed = dot(normals[:, cell], normal, mode=(1, 1)) < -facing

        # the face of the previous evaluation is released with a doubled tolerance.
        # this hysteresis prevents an oscillating activation of integration points
        # which are projected near the boundary of the primary surface
        previous = self.face[point] == face
        released = np.where(previous, 2 * tolerance, tolerance)

        # a projection is only valid if it is located inside a face of the primary
        # surface and if the (signed) distance is within the search distance
        inside = self.element_primary.inside(coordinates, released)
        valid = (
            converged
            & minimum
            & inside
            & opposed
            & crossed
            & (gap < max_gap)
            & (gap > -depth)
        )

        if not np.any(valid):
            self.face[:] = -1
            return None

        # if an integration point is projected on more than one face, then the closest
        # face is used. the distance is measured to the closest point which is located
        # inside a face, i.e. with clipped natural element coordinates. this is
        # essential: a criterion which is based on the gap is ambiguous for integration
        # points which are located near the edges of the faces of the primary surface
        # and leads to an oscillating face-assignment between the iterations
        hc = self.element_primary.function(self.element_primary.clip(coordinates))
        distance = norm(
            points[:, point] - np.einsum("ap,aip->ip", hc, vertices_face), axis=0
        )

        score = np.where(valid, distance, np.inf)

        # the face of the previous evaluation is kept as long as the projection is
        # still located inside this face. this hysteresis is essential for the
        # convergence: without it, the face-assignment of an integration point, which
        # is located on an edge or on a point of the primary surface, oscillates
        # between the iterations of the Newton-Raphson method
        score[valid & previous] = -1.0

        order = np.lexsort((score, point))

        best = np.ones(len(order), dtype=bool)
        best[1:] = point[order][1:] != point[order][:-1]
        best = order[best]
        best = best[valid[best]]

        point, face = point[best], face[best]
        gap, normal, a = gap[best], normal[..., best], a[..., best]
        metric, curvature = metric[..., best], curvature[..., best]
        h, dhdr = h[..., best], dhdr[..., best]

        # store the face-assignment for the next evaluation
        self.face[:] = -1
        self.face[point] = face

        # the arrays of the face-pairs in contact are selected by advanced indexing of
        # their last axis, which results in arrays that are not contiguous in memory
        return contiguous(
            {
                "point": point,
                "face": face,
                "points": points[:, point],
                "coordinates": coordinates[:, best],
                "gap": gap,
                "normal": normal,
                "tangents": a,
                "metric": metric,
                "curvature": curvature,
                "h": h,
                "dhdr": dhdr,
            }
        )

    def variations_gap(self, kinematics):
        r"""Return the variation of the gap w.r.t. the displacements of the points of a
        face-pair.

        Parameters
        ----------
        kinematics : dict
            The contact kinematics, see :meth:`~ContactSurfacePair.kinematics`.

        Returns
        -------
        list of ndarray of shape (nvars, npairs)
            The variation of the gap :math:`\delta g = \boldsymbol{b} \cdot \delta
            \boldsymbol{u}` for the secondary and the primary surface.

        Notes
        -----
        The variation of the gap does not include the variation of the unit normal
        vector nor the variation of the projected coordinates, because both are
        orthogonal to the gap vector :math:`\boldsymbol{d} = g\ \boldsymbol{n}`.

        ..  math::

            \delta g = \left(
                \delta \boldsymbol{u} - \delta \bar{\boldsymbol{u}}
            \right) \cdot \boldsymbol{n}
        """

        point = kinematics["point"]
        normal = kinematics["normal"]
        npairs = len(point)

        # shape functions of the secondary (h) and of the primary (hp) faces
        h = self.h[:, point // self.ncells]
        hp = kinematics["h"]

        # the degrees of freedom of a face are the components "i" of the displacements
        # of its points "a", hence the dyadic products of the shape functions and the
        # vector-valued quantities are reshaped to a flat dof-axis
        return [
            dya(h, normal, mode=1).reshape(self.nvars, npairs),
            -dya(hp, normal, mode=1).reshape(self.nvars_primary, npairs),
        ]

    def variations(self, kinematics):
        r"""Return the variations of the gap and of the surface quantities of the
        primary surface w.r.t. the displacements of the points of a face-pair.

        Parameters
        ----------
        kinematics : dict
            The contact kinematics, see :meth:`~ContactSurfacePair.kinematics`.

        Returns
        -------
        b : list of ndarray of shape (nvars, npairs)
            The variation of the gap :math:`\delta g = \boldsymbol{b} \cdot \delta
            \boldsymbol{u}` for the secondary and the primary surface.
        A : ndarray of shape (dim - 1, nvars_primary, npairs)
            The variation :math:`A_\alpha = \boldsymbol{n} \cdot \delta
            \boldsymbol{a}_\alpha` of the primary surface.
        B : list of ndarray of shape (dim - 1, nvars, npairs)
            The variation :math:`B_\alpha = \boldsymbol{a}_\alpha \cdot \delta
            \boldsymbol{d}` for the secondary and the primary surface.
        """

        point = kinematics["point"]
        normal = kinematics["normal"]
        tangents = kinematics["tangents"]

        npairs = len(point)
        nsurface = self.dim - 1

        h = self.h[:, point // self.ncells]
        hp = kinematics["h"]
        dhdr = kinematics["dhdr"]

        b = self.variations_gap(kinematics)
        B = [
            np.einsum("ap,Jip->Jaip", h, tangents).reshape(
                nsurface, self.nvars, npairs
            ),
            -np.einsum("ap,Jip->Jaip", hp, tangents).reshape(
                nsurface, self.nvars_primary, npairs
            ),
        ]
        A = np.einsum("aJp,ip->Jaip", dhdr, normal).reshape(
            nsurface, self.nvars_primary, npairs
        )

        return b, A, B

    def variations_projection(self, kinematics, A, B, contravariant=None):
        r"""Return the change of the natural element coordinates of the projected points
        and of the outward unit normal vectors of the primary surface w.r.t. the
        displacements of the points of a face-pair.

        Parameters
        ----------
        kinematics : dict
            The contact kinematics, see :meth:`~ContactSurfacePair.kinematics`.
        A : ndarray of shape (dim - 1, nvars_primary, npairs)
            The variation :math:`A_\alpha` of the primary surface, see
            :meth:`variations`.
        B : list of ndarray of shape (dim - 1, nvars, npairs)
            The variation :math:`B_\alpha` for the secondary and the primary surface,
            see :meth:`variations`.
        contravariant : ndarray of shape (dim - 1, dim, npairs) or None, optional
            The contravariant tangent vectors :math:`\boldsymbol{a}^\alpha` of the
            primary surface at the projected points (default is None). If None, they
            are evaluated from the metric and the tangent vectors.

        Returns
        -------
        Xi : ndarray of shape (dim - 1, nvars + nvars_primary, npairs)
            The change :math:`\Delta \xi^\alpha` of the natural element coordinates of
            the projected points.
        N : ndarray of shape (dim, nvars + nvars_primary, npairs)
            The change :math:`\Delta \boldsymbol{n}` of the outward unit normal vectors.

        Notes
        -----
        The change of the natural element coordinates follows from the linearization of
        the closest-point projection with the modified metric :math:`H_{\alpha\beta} =
        a_{\alpha\beta} - g\ \kappa_{\alpha\beta}`, see Eq. :eq:`projection-change`.
        The variation :math:`A_\alpha` is zero for the face of the secondary surface.

        ..  math::
            :label: projection-change

            \Delta \xi^\alpha &= H^{\alpha\beta} \left(
                \Delta B_\beta + g\ \Delta A_\beta \right)

            \Delta \boldsymbol{n} &= -\boldsymbol{a}^\alpha \left(
                \Delta A_\alpha + \kappa_{\alpha\beta}\ \Delta \xi^\beta \right)
        """

        gap = kinematics["gap"]
        metric = kinematics["metric"]
        curvature = kinematics["curvature"]

        npairs = len(gap)
        zeros = np.zeros((self.dim - 1, self.nvars, npairs))
        A = np.concatenate([zeros, A], axis=1)
        B = np.concatenate(B, axis=1)

        # the inverse of a tensor is not contiguous in memory, which slows down the
        # contractions by einsum
        inverse_H = np.ascontiguousarray(inv(metric - gap * curvature))
        Xi = np.einsum("JKp,Kvp->Jvp", inverse_H, B + gap * A)

        if contravariant is None:
            inverse_metric = np.ascontiguousarray(inv(metric))
            contravariant = np.einsum(
                "JKp,Kip->Jip", inverse_metric, kinematics["tangents"]
            )

        N = -np.einsum(
            "Jip,Jvp->ivp",
            contravariant,
            A + np.einsum("JKp,Kvp->Jvp", curvature, Xi),
        )

        return Xi, N

    def dofs(self, kinematics):
        """Return the degrees of freedom of the face-pairs, i.e. the components of the
        displacements of the points of the face of the secondary surface followed by
        those of the face of the primary surface.

        Parameters
        ----------
        kinematics : dict
            The contact kinematics, see :meth:`~ContactSurfacePair.kinematics`.

        Returns
        -------
        ndarray of shape (npairs, nvars + nvars_primary)
            The degrees of freedom of the face-pairs.
        """

        cell = kinematics["point"] % self.ncells

        return np.concatenate(
            [
                self.dof[self.cells_faces[cell]].reshape(-1, self.nvars),
                self.dof[self.cells_faces_primary[kinematics["face"]]].reshape(
                    -1, self.nvars_primary
                ),
            ],
            axis=1,
        )

    def vector(self, kinematics, gradient):
        r"""Return the contact force vectors of the face-pairs.

        Parameters
        ----------
        kinematics : dict
            The contact kinematics, see :meth:`~ContactSurfacePair.kinematics`.
        gradient : ndarray of shape (npairs,)
            The first derivative :math:`\Phi'(g)` of the contact potential w.r.t. the
            gap, i.e. the negative contact pressure.

        Returns
        -------
        ndarray of shape (nvars + nvars_primary, npairs)
            The contact force vectors of the face-pairs, given for the degrees of
            freedom of :meth:`dofs`.

        Notes
        -----
        The contact traction is integrated on the faces of the secondary surface, see
        Eq. :eq:`contact-weak-form`. The equal and opposite contribution of the primary
        surface is evaluated at the projected points.

        ..  math::
            :label: contact-weak-form

            \delta \Pi_c = \int_{\Gamma} \Phi'(g) \left(
                \delta \boldsymbol{u} - \delta \bar{\boldsymbol{u}}
            \right) \cdot \boldsymbol{n}\ d\Gamma
        """

        q, c = np.divmod(kinematics["point"], self.ncells)
        dA = self.weight * self.dA[q, c] * gradient

        return dA * np.concatenate(self.variations_gap(kinematics))

    def assemble_vector(self, kinematics, gradient):
        r"""Return the assembled sparse contact force vector, see :meth:`vector`.

        Parameters
        ----------
        kinematics : dict
            The contact kinematics, see :meth:`~ContactSurfacePair.kinematics`.
        gradient : ndarray of shape (npairs,)
            The first derivative :math:`\Phi'(g)` of the contact potential w.r.t. the
            gap, i.e. the negative contact pressure.

        Returns
        -------
        scipy.sparse.csr_matrix
            The assembled sparse contact force vector.
        """

        values = self.vector(kinematics, gradient)

        return sparse_vector(values, self.dofs(kinematics), size=self.ndof)

    def matrix(self, kinematics, gradient, hessian, geometric=True):
        r"""Return the contact stiffness matrices of the face-pairs.

        Parameters
        ----------
        kinematics : dict
            The contact kinematics, see :meth:`~ContactSurfacePair.kinematics`.
        gradient : ndarray of shape (npairs,)
            The first derivative :math:`\Phi'(g)` of the contact potential w.r.t. the
            gap, i.e. the negative contact pressure.
        hessian : ndarray of shape (npairs,)
            The second derivative :math:`\Phi''(g)` of the contact potential w.r.t. the
            gap.
        geometric : bool, optional
            Flag to add the geometric part of the contact stiffness matrix (default is
            True).

        Returns
        -------
        ndarray of shape (nvars + nvars_primary, nvars + nvars_primary, npairs)
            The contact stiffness matrices of the face-pairs, given for the degrees of
            freedom of :meth:`dofs`.

        Notes
        -----
        The linearization of the variation of the gap is given in Eq.
        :eq:`contact-linearization` with the modified metric
        :math:`H_{\alpha\beta} = a_{\alpha\beta} - g\ \kappa_{\alpha\beta}` and
        :math:`M^{\alpha\beta} = a^{\alpha\gamma} \kappa_{\gamma\delta} H^{\delta\beta}`
        . The resulting stiffness matrix is symmetric.

        ..  math::
            :label: contact-linearization

            \Delta \delta g = &-H^{\alpha\beta} \left(
                A_\alpha \Delta B_\beta + B_\alpha \Delta A_\beta
            \right)

            &- g\ H^{\alpha\beta} A_\alpha \Delta A_\beta
             - M^{\alpha\beta} B_\alpha \Delta B_\beta

        The variations of both faces of a face-pair are stacked, where the variation
        :math:`A_\alpha` is zero for the face of the secondary surface. Then, the
        stiffness matrix of a face-pair is a sum of dyadic products, see Eq.
        :eq:`contact-stiffness`, which is evaluated by a single contraction.

        ..  math::
            :label: contact-stiffness

            \boldsymbol{K} = \Phi''\ \boldsymbol{b} \otimes \boldsymbol{b}
                - \Phi' \begin{bmatrix}
                    \boldsymbol{B} \\ \boldsymbol{A}
                \end{bmatrix}^T \begin{bmatrix}
                    \boldsymbol{M} & \boldsymbol{H}^{-1} \\
                    \boldsymbol{H}^{-1} & g\ \boldsymbol{H}^{-1}
                \end{bmatrix} \begin{bmatrix}
                    \boldsymbol{B} \\ \boldsymbol{A}
                \end{bmatrix}
        """

        q, c = np.divmod(kinematics["point"], self.ncells)
        dA = self.weight * self.dA[q, c]

        b, A, B = self.variations(kinematics)

        # the material part, given as a dyadic product of the left (V) and the right
        # (W) vectors
        V = np.concatenate(b)[None]
        W = dA * hessian * V

        if geometric:
            gap = kinematics["gap"]
            metric = kinematics["metric"]
            curvature = kinematics["curvature"]

            # inverse of the modified metric and the curvature-related fourth-order
            # term. both the metric and the modified metric are positive definite, this
            # is ensured by the contact search
            inverse_H = inv(metric - gap * curvature)
            M = dot(dot(inv(metric), curvature), inverse_H)

            S = np.concatenate(
                [
                    np.concatenate([M, inverse_H], axis=1),
                    np.concatenate([inverse_H, gap * inverse_H], axis=1),
                ]
            )

            # the stacked variations of the face-pair
            zeros = np.zeros((len(A), self.nvars, A.shape[-1]))
            VG = np.concatenate(
                [np.concatenate(B, axis=1), np.concatenate([zeros, A], axis=1)]
            )
            WG = -dA * gradient * np.einsum("JKp,Kip->Jip", S, VG)

            V = np.concatenate([V, VG])
            W = np.concatenate([W, WG])

        return np.einsum("Jip,Jjp->ijp", V, W)

    def assemble_matrix(self, kinematics, gradient, hessian, geometric=True):
        r"""Return the assembled sparse contact stiffness matrix, see :meth:`matrix`.

        Parameters
        ----------
        kinematics : dict
            The contact kinematics, see :meth:`~ContactSurfacePair.kinematics`.
        gradient : ndarray of shape (npairs,)
            The first derivative :math:`\Phi'(g)` of the contact potential w.r.t. the
            gap, i.e. the negative contact pressure.
        hessian : ndarray of shape (npairs,)
            The second derivative :math:`\Phi''(g)` of the contact potential w.r.t. the
            gap.
        geometric : bool, optional
            Flag to add the geometric part of the contact stiffness matrix (default is
            True).

        Returns
        -------
        scipy.sparse.csr_matrix
            The assembled sparse contact stiffness matrix.
        """

        values = self.matrix(kinematics, gradient, hessian, geometric=geometric)
        pattern = sparsity_pattern(self.dofs(kinematics), self.ndof, self.dim)

        return sparse_matrix(values, pattern, self.dim)

    def anchors(self, kinematics, statevars):
        r"""Return the anchors (stick points) of the integration points in contact,
        given as faces of the primary surface and natural element coordinates, along
        with the fraction of the increment after the first contact.

        Parameters
        ----------
        kinematics : dict
            The contact kinematics, see :meth:`~ContactSurfacePair.kinematics`.
        statevars : dict
            The state variables of the last converged increment, i.e. the deformed
            coordinates of all points of the mesh ``points``, the faces of the anchors
            ``face`` of all integration points of the secondary surface (-1 for an
            integration point which is not in contact) and the natural element
            coordinates of the anchors ``coordinates``.

        Returns
        -------
        face : ndarray of shape (npairs,)
            The faces of the primary surface of the anchors, i.e. the faces of the
            projected points.
        coordinates : ndarray of shape (dim - 1, npairs)
            The natural element coordinates of the anchors.
        scale : ndarray of shape (npairs,)
            The fraction :math:`s` of the increment after the first contact, see Eq.
            :eq:`friction-first-contact`.
        dscale : ndarray of shape (npairs,)
            The derivative of the fraction w.r.t. the gap.

        Notes
        -----
        An anchor is a material point of the primary surface, given on the face to
        which the integration point is assigned now. The anchor of an integration point
        which is already in contact at the beginning of the increment is taken from the
        state variables. If the integration point has slid over an edge of a face, its
        anchor is located on another face. Then, the anchor is transferred to the
        current face by the projection of its converged position on the converged
        current face. Hence, the anchor is fixed within the increment and the
        linearization is exact.

        An integration point which comes into contact within the increment is anchored
        at the projection of its converged position on the converged current face. Its
        elastic slip is scaled by the fraction :math:`s` of the increment after the
        (linearly interpolated) first contact, where the gap is zero, see Eq.
        :eq:`friction-first-contact`, with the gap :math:`g_n` of the converged
        position w.r.t. the converged current face. This avoids friction forces from
        the tangential movement before the contact is established, also for large
        increments. The same approach is used by :class:`felupe.ContactRigidPlane`.
        An integration point of a Nitsche contact may be in contact at a (small)
        positive gap, see :class:`~felupe_contact.SolidBodyContactNitsche`. It has not
        touched the primary surface yet, i.e. its fraction is zero.

        ..  math::
            :label: friction-first-contact

            s = \begin{cases}
                \max \left( \dfrac{-g}{g_n - g},\ 0 \right) & g_n > 0 \\
                1 & \text{else}
            \end{cases}
        """

        point, face, gap = kinematics["point"], kinematics["face"], kinematics["gap"]

        anchor = statevars["face"][point]
        coordinates = statevars["coordinates"][:, point]

        scale = np.ones_like(gap)
        dscale = np.zeros_like(gap)

        # the anchors which are not located on the current face, i.e. of the new
        # integration points (no anchor) or of integration points which have slid over
        # an edge of a face
        new = anchor < 0
        transfer = anchor != face

        if not np.any(transfer):
            return anchor, coordinates, scale, dscale

        x = statevars["points"]
        source = np.zeros((self.dim, np.count_nonzero(transfer)))
        is_new = new[transfer]

        # the converged positions of the new integration points
        if np.any(new):
            q, c = np.divmod(point[new], self.ncells)
            vertices = self.vertices(x, self.cells_faces[c])
            source[:, is_new] = np.einsum("ap,aip->ip", self.h[:, q], vertices)

        # the converged positions of the anchors on another face
        other = transfer & ~new

        if np.any(other):
            vertices = self.vertices(x, self.cells_faces_primary[anchor[other]])
            h = self.element_primary.function(coordinates[:, other])
            source[:, ~is_new] = np.einsum("ap,aip->ip", h, vertices)

        # the projections on the converged current faces
        vertices = self.vertices(x, self.cells_faces_primary[face[transfer]])
        xi = closest_point_projection(source, vertices, self.element_primary)[0]

        anchor[transfer] = face[transfer]
        coordinates[:, transfer] = xi

        if np.any(new):
            # the converged gaps of the new integration points
            vertices = vertices[..., is_new]
            h, dhdr, _ = self.element_primary.evaluate(xi[:, is_new])
            normal = unit_normals(
                np.einsum("aJp,aip->Jip", dhdr, vertices),
                self.orientation_primary[face[new]],
            )
            gap_n = dot(
                source[:, is_new] - np.einsum("ap,aip->ip", h, vertices),
                normal,
                mode=(1, 1),
            )

            # the fraction of the increment after the first contact. an integration
            # point at a positive gap (a Nitsche contact) has not touched the primary
            # surface yet
            g = gap[new]
            s, ds = np.ones_like(g), np.zeros_like(g)
            s[gap_n > 0] = 0.0

            first = (gap_n > 0) & (g < 0)
            s[first] = -g[first] / (gap_n[first] - g[first])
            ds[first] = -gap_n[first] / (gap_n[first] - g[first]) ** 2

            scale[new], dscale[new] = s, ds

        return anchor, coordinates, scale, dscale

    def relocate(self, points, vertices, tangents, coordinates, maxiter=8, tol=1e-12):
        r"""Return the natural element coordinates of the anchors on the faces of the
        primary surface, which are located at given points in the tangent planes of
        the projected points.

        Parameters
        ----------
        points : ndarray of shape (dim, npairs)
            The points :math:`\bar{\boldsymbol{x}} - \boldsymbol{e}_{ref}` in the
            tangent planes of the projected points.
        vertices : ndarray of shape (npoints_per_face, dim, npairs)
            The deformed coordinates of the points of the faces of the primary surface.
        tangents : ndarray of shape (dim - 1, dim, npairs)
            The tangent vectors :math:`\boldsymbol{a}_\alpha` at the projected points.
        coordinates : ndarray of shape (dim - 1, npairs)
            The initial natural element coordinates of the anchors.
        maxiter : int, optional
            The maximum number of local Newton iterations (default is 8).
        tol : float, optional
            The tolerance for the local Newton iterations (default is 1e-12).

        Returns
        -------
        ndarray of shape (dim - 1, npairs)
            The natural element coordinates of the anchors.

        Notes
        -----
        The tangential part of the relative position of an anchor
        :math:`\hat{\boldsymbol{x}}(\xi_{ref})` and a given point
        :math:`\boldsymbol{y}` is zero, see Eq. :eq:`friction-relocate`, i.e. the
        elastic slip of an integration point w.r.t. its new anchor is the
        return-mapped elastic slip :math:`\boldsymbol{e}_{ref}` for
        :math:`\boldsymbol{y} = \bar{\boldsymbol{x}} - \boldsymbol{e}_{ref}`. The
        equation is solved by a few Newton iterations, where the initial coordinates
        are the first-order estimate :math:`\xi^\alpha - a^{\alpha\beta}\
        \boldsymbol{a}_\beta \cdot \boldsymbol{e}_{ref}`.

        ..  math::
            :label: friction-relocate

            \boldsymbol{a}_\alpha \cdot \left(
                \boldsymbol{y} - \hat{\boldsymbol{x}}(\xi_{ref})
            \right) = 0
        """

        element = self.element_primary
        coordinates = element.clip(coordinates, extent=2.0)

        for _ in range(maxiter):
            x = np.einsum("ap,aip->ip", element.function(coordinates), vertices)
            a = np.einsum("aJp,aip->Jip", element.gradient(coordinates), vertices)

            residual = np.einsum("Jip,ip->Jp", tangents, points - x)
            jacobian = np.einsum("Jip,Kip->JKp", tangents, a)

            step = np.einsum("JKp,Kp->Jp", inv(jacobian), residual)
            coordinates = element.clip(coordinates + step, extent=2.0)

            if np.all(np.abs(step) < tol):
                break

        return coordinates

    def friction(
        self,
        kinematics,
        statevars,
        x,
        pressure,
        dpressure,
        stiffness,
        friction,
        stress=None,
    ):
        r"""Return the tangential contact tractions of a Coulomb friction law, evaluated
        by a return mapping from the state of the last converged increment, together
        with the trial anchors.

        Parameters
        ----------
        kinematics : dict
            The contact kinematics, see :meth:`~ContactSurfacePair.kinematics`.
        statevars : dict
            The state variables of the last converged increment, see :meth:`anchors`.
        x : ndarray of shape (npoints, dim)
            The deformed coordinates of all points of the mesh.
        pressure : ndarray of shape (npairs,)
            The contact pressure :math:`p`.
        dpressure : ndarray of shape (npairs,)
            The derivative of the contact pressure w.r.t. the gap.
        stiffness : tuple of ndarray of shape (npairs,)
            The tangential penalty stiffness :math:`\epsilon_t` as tangential traction
            per unit elastic slip and its derivative w.r.t. the gap, see
            :meth:`SolidBodyContact.tangential_penalty()
            <felupe_contact.SolidBodyContact.tangential_penalty>`.
        friction : float
            The friction coefficient :math:`\mu`. An infinite friction coefficient
            prevents sliding.
        stress : ndarray of shape (dim, npairs) or None, optional
            The tangential part :math:`\boldsymbol{\lambda}_T` of the traction vector of
            the solid body of the secondary surface, which is subtracted from the trial
            tangential traction of a Nitsche contact, see
            :class:`~felupe_contact.SolidBodyContactNitsche` (default is None). If
            None, the trial tangential traction is given by the tangential penalty
            stiffness only.

        Returns
        -------
        dict
            A dict with the tangential tractions ``traction`` of shape ``(dim,
            npairs)``, the mask of sliding integration points ``slide``, the trial
            anchors ``face`` and ``coordinates`` for the next increment and the
            intermediate results which are required by :meth:`matrix_friction`.

        Notes
        -----
        The anchor (stick point) of an integration point is a material point
        :math:`\bar{\boldsymbol{x}}_{ref}` of the primary surface, see :meth:`anchors`.
        The trial elastic slip is the tangential part of the relative position of the
        integration point and its anchor, see Eq. :eq:`friction-elastic-slip`. For a
        rigid primary surface, which doesn't rotate, this is the elastic slip of
        :class:`felupe.ContactRigidPlane`.

        ..  math::
            :label: friction-elastic-slip

            \boldsymbol{P}_t &= \boldsymbol{1} - \boldsymbol{n} \otimes \boldsymbol{n}

            \boldsymbol{e} &= s\ \boldsymbol{P}_t \left(
                \boldsymbol{x} - \bar{\boldsymbol{x}}_{ref} \right)

        The trial tangential traction is checked against the Coulomb limit, see Eq.
        :eq:`friction-return-mapping`. If the limit is exceeded, the integration point
        slides and the traction is projected on the limit.

        ..  math::
            :label: friction-return-mapping

            \boldsymbol{t}_t^{trial} &= \epsilon_t\ \boldsymbol{e}

            \boldsymbol{t}_t &= \begin{cases}
                \boldsymbol{t}_t^{trial} & |\boldsymbol{t}_t^{trial}| \le \mu\ p
                    \quad \text{(stick)} \\
                \mu\ p\ \dfrac{\boldsymbol{e}}{|\boldsymbol{e}|} & \text{else}
                    \quad \text{(slide)}
            \end{cases}

        The anchor of a sticking integration point is kept. For a sliding integration
        point (or one which comes into contact), the new anchor is located on the
        current face at the return-mapped elastic slip :math:`\boldsymbol{e}_{ref} =
        \boldsymbol{t}_t / \epsilon_t` behind the projected point
        :math:`\bar{\boldsymbol{x}}`, see :meth:`relocate`. Hence, the elastic slip
        w.r.t. the new anchor is :math:`\boldsymbol{e}_{ref}` and a sliding
        integration point is located on the limit for unchanged displacements. The new
        anchors are the trial state variables, i.e. they become the anchors of the next
        increment if the increment converges.

        The state variables are the anchors of the last converged increment, see
        :meth:`anchors`. Hence, the tangential tractions are functions of the
        displacements within an increment. An integration point, which is located on
        the limit, sticks. This is the case at the beginning of an increment for an
        integration point which slides in the last converged increment.

        For a Nitsche contact, the tangential part of the traction vector of the solid
        body is subtracted from the trial tangential traction, i.e.
        :math:`\boldsymbol{t}_t^{trial} = \epsilon_t\ \boldsymbol{e} -
        \boldsymbol{\lambda}_T`, and the return-mapped elastic slip is
        :math:`\boldsymbol{e}_{ref} = (\boldsymbol{t}_t + \boldsymbol{\lambda}_T) /
        \epsilon_t`, see :class:`~felupe_contact.SolidBodyContactNitsche`.
        """

        point, face = kinematics["point"], kinematics["face"]
        normal = kinematics["normal"]

        # the converged anchors of the integration points: a negative face denotes an
        # integration point which was not in contact in the last converged increment
        anchored = statevars["face"][point] >= 0
        anchor, coordinates, scale, dscale = self.anchors(kinematics, statevars)

        # the deformed coordinates of the anchors, which move with the faces of the
        # primary surface
        h_ref = self.element_primary.function(coordinates)
        vertices = self.vertices(x, self.cells_faces_primary[anchor])
        x_ref = np.einsum("ap,aip->ip", h_ref, vertices)

        # the relative position of the integration points and their anchors and the
        # (trial) elastic slip
        w = kinematics["points"] - x_ref
        nw = np.einsum("ip,ip->p", normal, w)
        e0 = w - normal * nw
        e = scale * e0

        # the trial tangential traction (minus the tangential traction of the solid
        # body for a Nitsche contact)
        stiffness, dstiffness = stiffness
        trial = stiffness * e

        if stress is not None:
            trial = trial - stress

        norm_trial = norm(trial, axis=0)

        # the integration points which slide: the trial traction exceeds the limit
        limit = friction * pressure
        slide = np.zeros(len(point), dtype=bool)

        # a relative tolerance assigns an integration point, which is located on the
        # limit, e.g. at the beginning of an increment, to the sticking ones
        if np.isfinite(friction):
            slide = norm_trial > (1 + np.sqrt(np.finfo(float).eps)) * limit

        # return mapping of the tangential traction and of the elastic slip
        traction = trial.copy()
        e_ref = e.copy()

        if np.any(slide):
            ratio = limit[slide] / norm_trial[slide]
            traction[:, slide] *= ratio

            # the elastic slip which reproduces the return-mapped tangential traction
            if stress is None:
                e_ref[:, slide] *= ratio
            else:
                total = traction[:, slide] + stress[:, slide]
                e_ref[:, slide] = total / stiffness[slide]

        # the contravariant tangent vectors. the inverse of a tensor is not contiguous
        # in memory, which slows down the contractions by einsum
        inverse_metric = np.ascontiguousarray(inv(kinematics["metric"]))
        contravariant = np.einsum(
            "JKp,Kip->Jip", inverse_metric, kinematics["tangents"]
        )

        # the trial anchors: a sticking integration point keeps its anchor, otherwise
        # the anchor is located on the current face behind the projected point
        keep = ~slide & anchored
        coordinates_new = coordinates.copy()

        if not np.all(keep):
            move = ~keep
            coordinates_new[:, move] = self.relocate(
                points=kinematics["points"][:, move]
                - kinematics["gap"][move] * normal[:, move]
                - e_ref[:, move],
                vertices=vertices[..., move],
                tangents=kinematics["tangents"][..., move],
                coordinates=kinematics["coordinates"][:, move]
                - np.einsum("Jip,ip->Jp", contravariant[..., move], e_ref[:, move]),
            )

        return {
            "traction": traction,
            "trial": trial,
            "slide": slide,
            "face": face,
            "coordinates": coordinates_new,
            "e": e,
            "e0": e0,
            "w": w,
            "nw": nw,
            "scale": scale,
            "dscale": dscale,
            "h_ref": h_ref,
            "stiffness": stiffness,
            "dstiffness": dstiffness,
            "limit": limit,
            "dpressure": dpressure,
            "friction": friction,
            "contravariant": contravariant,
        }

    def vector_friction(self, kinematics, results):
        r"""Return the friction force vectors of the face-pairs.

        Parameters
        ----------
        kinematics : dict
            The contact kinematics, see :meth:`~ContactSurfacePair.kinematics`.
        results : dict
            The results of the friction law, see :meth:`friction`.

        Returns
        -------
        ndarray of shape (nvars + nvars_primary, npairs)
            The friction force vectors of the face-pairs, given for the degrees of
            freedom of :meth:`dofs`.

        Notes
        -----
        The tangential traction acts on the integration point of the secondary surface
        and, equal and opposite, on the material point of the primary surface at the
        projection, see Eq. :eq:`friction-weak-form`.

        ..  math::
            :label: friction-weak-form

            \delta W_t = \int_{\Gamma} \boldsymbol{t}_t \cdot \left(
                \delta \boldsymbol{u} - \delta \bar{\boldsymbol{u}}
            \right)\ d\Gamma
        """

        point = kinematics["point"]
        npairs = len(point)

        q, c = np.divmod(point, self.ncells)
        dA = self.weight * self.dA[q, c]

        traction = results["traction"]

        return dA * np.concatenate(
            [
                dya(self.h[:, q], traction, mode=1).reshape(self.nvars, npairs),
                -dya(kinematics["h"], traction, mode=1).reshape(
                    self.nvars_primary, npairs
                ),
            ]
        )

    def matrix_friction(self, kinematics, results, geometric=True, symmetric=False):
        r"""Return the friction stiffness matrices of the face-pairs.

        Parameters
        ----------
        kinematics : dict
            The contact kinematics, see :meth:`~ContactSurfacePair.kinematics`.
        results : dict
            The results of the friction law, see :meth:`friction`.
        geometric : bool, optional
            Flag to add the geometric part of the friction stiffness matrix, i.e. the
            change of the normal vector and of the projected point (default is True).
        symmetric : bool, optional
            Flag to return the symmetric part of the friction stiffness matrix
            (default is False).

        Returns
        -------
        ndarray of shape (nvars + nvars_primary, nvars + nvars_primary, npairs)
            The friction stiffness matrices of the face-pairs, given for the degrees of
            freedom of :meth:`dofs`. The rows are the test- and the columns are the
            trial-functions.

        Notes
        -----
        The linearization of the elastic slip, see Eq.
        :eq:`friction-elastic-slip-linearization`, contains the change of the
        relative position :math:`\boldsymbol{w} = \boldsymbol{x} -
        \bar{\boldsymbol{x}}_{ref}` and of the unit normal vector. The latter follows
        from the change of the natural element coordinates of the projection,
        :math:`\Delta \xi^\alpha = H^{\alpha\beta} (\Delta B_\beta + g\ \Delta
        A_\beta)`, see :meth:`matrix`.

        ..  math::
            :label: friction-elastic-slip-linearization

            \Delta \boldsymbol{e} &= s \left(
                \boldsymbol{P}_t\ \Delta \boldsymbol{w}
                - (\boldsymbol{n} \cdot \boldsymbol{w})\ \Delta \boldsymbol{n}
                - \boldsymbol{n} \otimes \boldsymbol{w} \cdot \Delta \boldsymbol{n}
            \right) + \boldsymbol{P}_t\ \boldsymbol{w}\ \frac{\partial s}{\partial g}\
                \Delta g

            \Delta \boldsymbol{n} &= -\boldsymbol{a}^\alpha \left(
                \Delta A_\alpha + \kappa_{\alpha\beta}\ \Delta \xi^\beta \right)

        The linearization of the tangential traction is given in Eq.
        :eq:`friction-traction-linearization` for sticking and for sliding integration
        points, with :math:`\hat{\boldsymbol{t}} = \boldsymbol{e} / |\boldsymbol{e}|`.

        ..  math::
            :label: friction-traction-linearization

            \Delta \boldsymbol{t}_t &= \epsilon_t\ \Delta \boldsymbol{e}
                + \boldsymbol{e}\ \Delta \epsilon_t \quad \text{(stick)}

            \Delta \boldsymbol{t}_t &= \frac{\mu\ p}{|\boldsymbol{e}|} \left(
                \boldsymbol{1} - \hat{\boldsymbol{t}} \otimes \hat{\boldsymbol{t}}
            \right) \Delta \boldsymbol{e} + \mu\ \hat{\boldsymbol{t}}\ \Delta p
                \quad \text{(slide)}

        The stiffness matrix of a face-pair follows from the linearization of the
        virtual work :eq:`friction-weak-form`, which includes the change of the shape
        functions of the primary surface at the projected point. It is not symmetric.
        """

        point = kinematics["point"]
        npairs = len(point)

        q, c = np.divmod(point, self.ncells)
        dA = self.weight * self.dA[q, c]

        h, hp = self.h[:, q], kinematics["h"]

        E, b, Xi, _ = self.variations_slip(kinematics, results, geometric=geometric)

        # the change of the trial tangential traction and of the tangential traction
        trial = results["stiffness"] * E + results["e"][:, None] * (
            results["dstiffness"] * b
        )
        T = self.variations_friction(results, trial, results["dpressure"] * b)

        # the rows of the secondary (test) and of the primary surface
        K = np.concatenate(
            [
                np.einsum("ap,ivp->aivp", h, T).reshape(self.nvars, -1, npairs),
                -np.einsum("ap,ivp->aivp", hp, T).reshape(
                    self.nvars_primary, -1, npairs
                ),
            ]
        )

        # the change of the shape functions of the primary surface at the projection
        if geometric:
            K[self.nvars :] -= np.einsum(
                "aJp,ip,Jvp->aivp", kinematics["dhdr"], results["traction"], Xi
            ).reshape(self.nvars_primary, -1, npairs)

        K *= dA

        if symmetric:
            K = (K + K.transpose(1, 0, 2)) / 2

        return K

    def variations_slip(self, kinematics, results, geometric=True):
        r"""Return the change of the elastic slip of the friction w.r.t. the
        displacements of the points of a face-pair, see Eq.
        :eq:`friction-elastic-slip-linearization`.

        Parameters
        ----------
        kinematics : dict
            The contact kinematics, see :meth:`~ContactSurfacePair.kinematics`.
        results : dict
            The results of the friction law, see :meth:`friction`.
        geometric : bool, optional
            Flag to include the change of the normal vector and of the projected point
            (default is True).

        Returns
        -------
        E : ndarray of shape (dim, nvars + nvars_primary, npairs)
            The change of the elastic slip :math:`\Delta \boldsymbol{e}`.
        b : ndarray of shape (nvars + nvars_primary, npairs)
            The variation of the gap, see :meth:`variations_gap`.
        Xi : ndarray of shape (dim - 1, nvars + nvars_primary, npairs) or None
            The change of the natural element coordinates of the projected points, see
            :meth:`variations_projection`. None if ``geometric`` is False.
        N : ndarray of shape (dim, nvars + nvars_primary, npairs) or None
            The change of the outward unit normal vectors, see
            :meth:`variations_projection`. None if ``geometric`` is False.
        """

        normal = kinematics["normal"]
        npairs = len(kinematics["point"])

        h = self.h[:, kinematics["point"] // self.ncells]

        b, A, B = self.variations(kinematics)
        b = np.concatenate(b)

        # the change of the relative position of the integration point and its anchor
        identity = np.eye(self.dim)
        W = np.concatenate(
            [
                np.einsum("ap,ij->iajp", h, identity).reshape(
                    self.dim, self.nvars, npairs
                ),
                -np.einsum("ap,ij->iajp", results["h_ref"], identity).reshape(
                    self.dim, self.nvars_primary, npairs
                ),
            ],
            axis=1,
        )

        # the change of the elastic slip
        E = W - normal[:, None] * np.einsum("ip,ivp->vp", normal, W)
        Xi, N = None, None

        if geometric:
            # the change of the natural element coordinates of the projection and of
            # the unit normal vector
            Xi, N = self.variations_projection(
                kinematics, A, B, contravariant=results["contravariant"]
            )

            w = results["w"]
            E -= results["nw"] * N + normal[:, None] * np.einsum("ip,ivp->vp", w, N)

        E = results["scale"] * E + results["e0"][:, None] * (results["dscale"] * b)

        return E, b, Xi, N

    @staticmethod
    def variations_friction(results, trial, pressure):
        r"""Return the change of the tangential traction of the friction, see Eq.
        :eq:`friction-traction-linearization`.

        Parameters
        ----------
        results : dict
            The results of the friction law, see :meth:`friction`.
        trial : ndarray of shape (dim, nvars, npairs)
            The change of the trial tangential traction.
        pressure : ndarray of shape (nvars, npairs)
            The change of the contact pressure.

        Returns
        -------
        ndarray of shape (dim, nvars, npairs)
            The change of the tangential traction. The change of a sticking integration
            point is the change of the trial tangential traction. A sliding integration
            point is located on the Coulomb limit, i.e. only the change of the
            direction of the trial tangential traction and the change of the contact
            pressure contribute.
        """

        T = trial.copy()
        slide = results["slide"]

        if np.any(slide):
            ts = results["trial"][:, slide]
            ts_norm = norm(ts, axis=0)
            direction = ts / ts_norm

            # the change of the direction and of the limit of the tangential traction
            Ts = trial[..., slide]
            Ts = Ts - direction[:, None] * np.einsum("ip,ivp->vp", direction, Ts)
            limit = results["friction"] * direction[:, None] * pressure[:, slide]

            T[..., slide] = limit + results["limit"][slide] / ts_norm * Ts

        return T


class SolidBodyContact:
    r"""A contact between the surfaces of two solid bodies with optional Coulomb
    friction, formulated for three-dimensional, plane strain and axisymmetric problems.

    Parameters
    ----------
    field : SolidBody or FieldContainer
        The solid body of the secondary (slave) surface, e.g. a
        :class:`~felupe.SolidBody`, or a field container with a displacement field. The
        weak form of the contact is integrated on the faces of this surface. For a solid
        body (or a field container on the region of a solid body), the boundary region
        of its region is created, which contains all faces on the outline of its mesh
        (or the faces within ``mask``). A field container on a boundary region, e.g. on
        a :class:`~felupe.RegionHexahedronBoundary` or on a
        :class:`~felupe.RegionQuadBoundary`, is used as contact surface.
    field_primary : SolidBody or FieldContainer or None, optional
        The solid body of the primary (master) surface or a field container with a
        displacement field, see ``field`` (default is None). The integration points of
        the secondary surface are projected on the faces of this surface. If None, the
        secondary surface (or the faces within ``mask_primary`` of the same solid body)
        is used as primary surface, i.e. all bodies of the mesh are able to touch each
        other. The meshes of both surfaces may be of different cell types (of the same
        dimension), e.g. hexahedrons and tetrahedrons.
    items : list of SolidBody or None, optional
        A list of items which are used to estimate the penalty stiffness (default is
        None). If None, the given solid bodies are used. If neither solid bodies nor
        items are given, ``penalty`` must be given.
    penalty : float or None, optional
        The penalty stiffness :math:`\epsilon` as contact traction per unit penetration
        (default is None). If None, the penalty stiffness is estimated from the mean
        stiffness of the degrees of freedom on both contact surfaces, see Eq.
        :eq:`contact-penalty`.
    penalty_scale : float, optional
        A scale factor which is applied on the estimated penalty stiffness (default is
        10.0). This has no effect if ``penalty`` is given. Increase this factor to
        reduce the penetration, decrease it if the Newton-Raphson method does not
        converge.
    smoothing : float or None, optional
        The length :math:`\delta` of the transition zone of the regularized penalty
        law, see Eq. :eq:`contact-pressure` (default is None). If None, a fraction of
        the characteristic size of the faces of the contact surfaces is used. A value
        of zero deactivates the regularization.
    two_pass : bool, optional
        Flag to evaluate the contact twice with exchanged roles of the surfaces, each
        with half of the contact potential (default is False). This removes the bias
        which is introduced by the choice of the secondary surface at the expense of a
        doubled evaluation time.
    max_distance : float or None, optional
        The maximum distance between an integration point of the secondary surface and
        a face of the primary surface which is considered by the contact search
        (default is None). If None, the characteristic size of the faces of the contact
        surfaces is used. This is the maximum penetration of an integration point in
        the last converged state. A penetrating integration point must have been
        located in front of its face or penetrated it by less than ``max_distance`` in
        the last converged state (crossing criterion). Within an increment, the maximum
        penetration is enlarged by the motion of the points since the last converged
        state, i.e. a large increment is detected, see
        :meth:`ContactSurfacePair.kinematics()
        <felupe_contact._solidbody_contact.ContactSurfacePair.kinematics>`. It must be
        smaller than the distance between two opposed faces which are not able to
        touch, e.g. the distance between the top and the bottom face of a body or
        between the free outer face of the secondary body and the back face of the
        primary body, because such a face-pair is detected as a deeply penetrated one
        otherwise. The penetration of a converged state is only a small fraction of the
        size of a face, i.e. the default covers the expected penetrations. Decrease it
        for a body which is thinner than the size of a face, e.g. a thin layer with one
        flat cell through its thickness. Increase it only for a small penalty stiffness
        with large penetrations.
    candidates : int, optional
        The number of candidate faces of the primary surface which are evaluated per
        integration point of the secondary surface (default is 8).
    tolerance : float, optional
        The relative tolerance for the natural element coordinates of the projected
        points (default is 0.1). A projection is valid if its coordinates are within
        ``[-1 - tolerance, 1 + tolerance]``.
    facing : float, optional
        The minimum opposition of the outward unit normal vectors of a face-pair
        (default is 0.1). Two faces are only able to touch each other if
        :math:`\boldsymbol{n} \cdot \boldsymbol{n}_{primary} < -facing`, i.e. if
        their outward unit normal vectors are opposed. A value of -1.0 deactivates this
        criterion.
    self_contact : bool, optional
        Flag to consider face-pairs which belong to the same body of the mesh (default
        is False), i.e. the contact of a body with itself. The bodies of a mesh are
        identified by their point-connectivity: two faces belong to the same body if
        they are connected by a path of cells. Two different solid bodies are always
        different bodies, even if they share points, e.g. a rubber part which is
        bonded to a metal part at a part of its surface. Their contact does not
        require self-contact, but the contact of the free surface of the rubber with
        itself does. For self-contact, ``max_distance`` must be smaller than the
        thickness of a body. A warning is raised if integration points are in contact
        with their own body in the undeformed configuration.
    geometric_stiffness : bool, optional
        Flag to add the geometric part of the contact stiffness matrix (default is
        True). This is required for a quadratic rate of convergence.
    mask : ndarray of bool or None, optional
        A mask of the points of the mesh of the secondary solid body (default is None).
        Only the faces on the outline of the mesh with all their points in the mask are
        used. If None, all faces on the outline are used. A mask requires a solid body
        (or a field container on the region of a solid body).
    mask_primary : ndarray of bool or None, optional
        A mask of the points of the mesh of the primary solid body, see ``mask``
        (default is None).
    friction : float, optional
        The Coulomb friction coefficient :math:`\mu` (default is 0.0). A friction
        coefficient of zero is a frictionless contact. An infinite friction coefficient,
        i.e. ``np.inf``, prevents sliding (a rough contact).
    elastic_slip : float or None, optional
        The allowable elastic slip :math:`\gamma` (a length) of sticking integration
        points (default is None). The tangential penalty stiffness is proportional to
        the contact pressure, see Eq. :eq:`friction-penalty`, i.e. a sticking
        integration point starts to slide at an elastic slip of :math:`\gamma`,
        independent of the contact pressure. If None, one percent of the
        characteristic size of the faces of the contact surfaces is used, unless
        ``penalty_tangential`` is given. Decrease it to reduce the elastic slip and
        increase it if the Newton-Raphson method does not converge.
    penalty_tangential : float or None, optional
        A constant tangential penalty stiffness :math:`\epsilon_t` as tangential
        traction per unit elastic slip (default is None). If given, it replaces the
        pressure-proportional tangential penalty stiffness of ``elastic_slip``, i.e.
        both must not be given.
    symmetric : bool, optional
        Flag to use the symmetric part of the stiffness matrix of the friction
        (default is False). The consistent stiffness matrix of the friction is not
        symmetric. Its symmetric part degrades the rate of convergence, but it enables
        solvers for symmetric matrices.

    Attributes
    ----------
    penalty : float or None
        The penalty stiffness. This is None until it is estimated on the first assembly.
    elastic_slip : float or None
        The allowable elastic slip of the friction. This is None for a constant
        tangential penalty stiffness.
    results : Results
        The results of the contact, e.g. the gap, the contact pressure and the
        tangential contact traction (shear) at the integration points of the secondary
        surface.

    Notes
    -----
    The contact constraints are enforced by a penalty regularization of the contact
    potential :math:`\Pi_c`, which is integrated on the faces of the secondary surface,
    see Eq. :eq:`contact-potential`. This is a segment-to-segment (surface-to-surface)
    formulation: the contact tractions are evaluated at the integration points of the
    secondary surface and are not lumped to its points.

    ..  math::
        :label: contact-potential

        \Pi_c = \int_\Gamma \Phi(g)\ d\Gamma

    The gap :math:`g` is evaluated by a closest-point projection of the deformed
    coordinates :math:`\boldsymbol{x}` of the integration points of the secondary
    surface onto the deformed primary surface, see Eq. :eq:`contact-gap`. The projected
    coordinates :math:`\bar{\boldsymbol{x}}` and the outward unit normal vector
    :math:`\boldsymbol{n}` of the primary surface are evaluated at the natural element
    coordinates of the projection.

    ..  math::
        :label: contact-gap

        g = \left( \boldsymbol{x} - \bar{\boldsymbol{x}} \right) \cdot \boldsymbol{n}

    The contact pressure :math:`p = -\Phi'(g)` is a regularized penalty law with a
    smooth transition of length :math:`\delta`, see Eq. :eq:`contact-pressure`. In
    contrast to the non-regularized penalty law, both the contact pressure and its
    derivative w.r.t. the gap are continuous. This removes the jump of the tangent
    stiffness at the activation of a contact and hence improves the rate of convergence
    of the Newton-Raphson method significantly.

    ..  math::
        :label: contact-pressure

        p(g) = \begin{cases}
            -\epsilon \left( g + \dfrac{\delta}{2} \right) & g \le -\delta \\
            \epsilon\ \dfrac{g^2}{2 \delta} & -\delta < g < 0 \\
            0 & g \ge 0
        \end{cases}

    If no penalty stiffness is given, it is estimated from the mean of the diagonal
    entries :math:`\bar{k}` of the stiffness matrices of the given ``items``, evaluated
    on the degrees of freedom of the points of a contact surface, and the mean area
    :math:`\bar{a} = A / n_{points}` per point of this surface, see Eq.
    :eq:`contact-penalty`. The softer of both contact surfaces is decisive. This
    estimate scales with :math:`E / h` and hence requires no manual tuning, neither for
    rubber-to-rubber nor for rubber-to-metal contacts. The points which are shared by
    faces of different bodies, e.g. at a bonded interface of a rubber part and a metal
    part, are skipped for the mean stiffness, because their stiffness contains the
    stiffness of both bodies. For items with mixed fields, e.g. a
    :class:`~felupe.SolidBody` with :class:`~felupe.NearlyIncompressible` on
    :class:`~felupe.FieldsMixed`, the diagonal entries of the statically condensed
    stiffness matrices are used, see
    :func:`~felupe_contact._solidbody_contact.condensed_diagonal`. Otherwise, the
    volumetric part of the stiffness would be missing.

    ..  math::
        :label: contact-penalty

        \epsilon = \text{scale} \cdot \min{\left(
            \frac{\bar{k}}{\bar{a}},\ \frac{\bar{k}_{primary}}{\bar{a}_{primary}}
        \right)}

    With a positive friction coefficient :math:`\mu`, the tangential contact
    tractions follow a Coulomb friction law with an elastic (penalty) stick and a
    return mapping, like the friction of :class:`~felupe.ContactRigidPlane`. The
    anchor (stick point) of an integration point of the secondary surface is a
    material point :math:`\bar{\boldsymbol{x}}_{ref}` of the primary surface, i.e. it
    moves with the primary surface. The elastic slip :math:`\boldsymbol{e}` is the
    tangential part of the relative position of the integration point and its anchor,
    see Eq. :eq:`friction-slip`.

    ..  math::
        :label: friction-slip

        \boldsymbol{e} = \left(
            \boldsymbol{1} - \boldsymbol{n} \otimes \boldsymbol{n}
        \right) \left( \boldsymbol{x} - \bar{\boldsymbol{x}}_{ref} \right)

    The tangential penalty stiffness :math:`\epsilon_t` is proportional to the
    contact pressure, see Eq. :eq:`friction-penalty`, where :math:`\gamma` is the
    allowable elastic slip. Hence, the tangential stiffness vanishes smoothly with the
    contact pressure, e.g. at the boundary of a contact zone. The tangential penalty
    stiffness is limited by the (normal) penalty stiffness. This limit is only active
    for large penetrations, e.g. in the first iterations of an increment, in which a
    contact is established. Alternatively, a constant tangential penalty stiffness is
    given by ``penalty_tangential``.

    ..  math::
        :label: friction-penalty

        \epsilon_t = \min{\left( \frac{\mu\ p}{\gamma},\ \epsilon \right)}

    The trial traction :math:`\boldsymbol{t}_t^{trial} = \epsilon_t\ \boldsymbol{e}`
    is checked against the Coulomb limit, see Eq. :eq:`friction-coulomb`. A sliding
    integration point is projected on the limit and its anchor is moved behind the
    projected point, i.e. the elastic slip of the next increment is the return-mapped
    elastic slip. The anchors are the state variables of the friction. They are only
    updated after a converged increment, see
    :meth:`ContactSurfacePair.friction()
    <felupe_contact._solidbody_contact.ContactSurfacePair.friction>`.

    ..  math::
        :label: friction-coulomb

        \boldsymbol{t}_t = \begin{cases}
            \boldsymbol{t}_t^{trial} & |\boldsymbol{t}_t^{trial}| \le \mu\ p
                \quad \text{(stick)} \\
            \mu\ p\ \dfrac{\boldsymbol{e}}{|\boldsymbol{e}|} & \text{else}
                \quad \text{(slide)}
        \end{cases}

    The tangential traction acts on the integration point of the secondary surface and,
    equal and opposite, on the projected point of the primary surface. The consistent
    stiffness matrix of the friction is not symmetric, see
    :meth:`ContactSurfacePair.matrix_friction()
    <felupe_contact._solidbody_contact.ContactSurfacePair.matrix_friction>`.

    A face-pair is only considered by the contact search if it is able to touch: faces
    which share at least one point are neighbours and are never in contact, faces which
    belong to the same body are only in contact if ``self_contact=True`` and the
    outward unit normal vectors of both faces must be opposed, see ``facing``. Without
    these criteria, a face would detect another face of its own body, which is located
    on the opposite side of the body or around a corner, as a valid contact partner.
    The bodies are identified by the cells of the given solid bodies or, for field
    containers on boundary regions, by the cells of the boundary regions. Two
    different solid bodies (without a common cell) are always different bodies, also
    if they share points, e.g. at a bonded interface of a rubber-metal part. Faces
    which share points are neighbours and never in contact, i.e. the faces of the
    bonded interface are skipped, while the free surface of the rubber is able to
    touch the metal without ``self_contact=True``.

    The contact search is designed for contact surfaces with all faces on the outline
    of the meshes. It is carried out in three phases, see
    :meth:`ContactSurfacePair.kinematics()
    <felupe_contact._solidbody_contact.ContactSurfacePair.kinematics>`: a tree-query
    on the centers of the faces of each body (broad phase), cheap and rigorous bounds
    of the faces, which discard most of the candidate face-pairs, and the closest-point
    projection of the remaining face-pairs (narrow phase). The face of the previous
    evaluation is always a candidate of an integration point (hysteresis). A
    penetrating integration point must have crossed its face since the last converged
    increment (crossing criterion), i.e. opposed faces which are located behind each
    other are never in contact, while a large increment is detected.

    All boundary regions of FElupe are supported: the faces of a boundary region of a
    three-dimensional mesh are (bi-) linear or quadratic quads or linear or quadratic
    triangles and the faces of a two-dimensional mesh are linear or quadratic lines
    (edges). For a solid body, the boundary region is created for the region of its
    displacement field. The boundary regions of triangles and tetrahedrons are created
    with at least as many integration points per face as points per face, see
    :func:`~felupe_contact._boundary.boundary_region`.

    ..  list-table:: The regions, boundary regions and faces of FElupe
        :header-rows: 1
        :widths: 35 45 20

        *   - Region
            - Boundary region
            - Face
        *   - :class:`~felupe.RegionQuad`
            - :class:`~felupe.RegionQuadBoundary`
            - ``line``
        *   - :class:`~felupe.RegionQuadraticQuad`
            - :class:`~felupe.RegionQuadraticQuadBoundary`
            - ``line3``
        *   - :class:`~felupe.RegionBiQuadraticQuad`
            - :class:`~felupe.RegionBiQuadraticQuadBoundary`
            - ``line3``
        *   - :class:`~felupe.RegionTriangle`
            - :class:`~felupe.RegionTriangleBoundary`
            - ``line``
        *   - :class:`~felupe.RegionQuadraticTriangle`
            - :class:`~felupe.RegionQuadraticTriangleBoundary`
            - ``line3``
        *   - :class:`~felupe.RegionTriangleMINI`
            - :class:`~felupe.RegionTriangleMINIBoundary`
            - ``line``
        *   - :class:`~felupe.RegionHexahedron`
            - :class:`~felupe.RegionHexahedronBoundary`
            - ``quad``
        *   - :class:`~felupe.RegionQuadraticHexahedron`
            - :class:`~felupe.RegionQuadraticHexahedronBoundary`
            - ``quad8``
        *   - :class:`~felupe.RegionTriQuadraticHexahedron`
            - :class:`~felupe.RegionTriQuadraticHexahedronBoundary`
            - ``quad9``
        *   - :class:`~felupe.RegionTetra`
            - :class:`~felupe.RegionTetraBoundary`
            - ``triangle``
        *   - :class:`~felupe.RegionQuadraticTetra`
            - :class:`~felupe.RegionQuadraticTetraBoundary`
            - ``triangle6``
        *   - :class:`~felupe.RegionTetraMINI`
            - :class:`~felupe.RegionTetraMINIBoundary`
            - ``triangle``

    In 2d, the out-of-plane behaviour is defined by the type of the displacement field:
    a :class:`~felupe.FieldPlaneStrain` or a :class:`~felupe.FieldAxisymmetric` is
    required, a (Cartesian) :class:`~felupe.Field` is not valid. For an axisymmetric
    field, the contact potential is integrated on the surface of revolution, i.e. the
    differential area of a face is the product of its differential length and the
    circumference :math:`2 \pi R` of the circle at its radial coordinate.

    ..  note::

        The meshes of both contact surfaces must share the points with the mesh of the
        global field container. Two separate meshes are combined by
        :meth:`MeshContainer.stack() <felupe.MeshContainer.stack>` or by a
        :class:`~felupe.MeshContainer` with ``merge=True``.

    ..  hint::

        The choice of the secondary surface matters for a single-pass contact: Use the
        softer and finer meshed surface as the secondary surface, e.g. the rubber
        surface of a rubber-to-metal contact. Alternatively, use ``two_pass=True``,
        which removes this bias but requires about twice the evaluation time.

    ..  hint::

        The contact surfaces do not need to be restricted to the region of interest: if
        all faces on the outline of a mesh are used, the contact is evaluated on both
        surfaces of a contact zone. This doubles the contact potential, i.e. it acts
        like a two-pass contact without its scale factors, and hence ``two_pass=True``
        is redundant in this case.

    ..  hint::

        The estimate of the penalty stiffness assumes an equal area per point of a
        contact surface. This is not the case for a boundary region of a mesh with
        quadratic cells (also of quadratic triangles and tetrahedrons), where the
        diagonal entries of the stiffness matrix differ between the points on the edges
        and the midpoints of a face. Hence the estimate is stiffer for quadratic cells. Decrease ``penalty_scale`` or use smaller load
        increments if the Newton-Raphson method does not converge.

    ..  hint::

        The contact is an item of FElupe, see :class:`felupe.mechanics.Item`, i.e. it
        is used with the plugins of a :class:`~felupe.Job`. Instead of decreasing the
        load increments of all substeps, add a :class:`~felupe.CutbackPlugin`, which
        subdivides only the substeps which fail to converge, and optionally a
        :class:`~felupe.LinesearchPlugin`, e.g. ``fem.Job(steps,
        plugins=[fem.CutbackPlugin(), fem.LinesearchPlugin()])``. The state of the
        contact search and the anchors of the friction are restored on a cutback by
        :meth:`checkpoint` and :meth:`restore`.

    ..  hint::

        A frictional contact is path-dependent. The transition from sticking to
        sliding of a whole contact zone (gross sliding) is the most demanding part for
        the Newton-Raphson method. Use smaller load increments there or add a
        :class:`~felupe.CutbackPlugin`. See :ref:`how-to-friction` for an example.

    Examples
    --------
    A rubber block is pressed on a (stiffer) block. Both blocks are meshed
    individually and are combined to a single mesh.

    ..  pyvista-plot::
        :context:

        >>> import felupe as fem
        >>> import numpy as np
        >>>
        >>> from felupe_contact import SolidBodyContact
        >>>
        >>> bottom = fem.Cube(a=(0, 0, 0), b=(1, 1, 1), n=(4, 4, 3))
        >>> top = fem.Cube(a=(0.15, 0.15, 1.02), b=(0.85, 0.85, 1.62), n=(3, 3, 3))
        >>> container = fem.MeshContainer([bottom, top], merge=True)
        >>> mesh = container.stack()
        >>>
        >>> region = fem.RegionHexahedron(mesh)
        >>> field = fem.FieldContainer([fem.Field(region, dim=3)])
        >>> solid = fem.SolidBody(umat=fem.NeoHooke(mu=1.0, bulk=50.0), field=field)

    The contact surfaces are created on the outline of the mesh of the solid body. All
    faces are used, i.e. all bodies of the mesh are able to touch each other.

    ..  pyvista-plot::
        :context:

        >>> contact = SolidBodyContact(solid)

    The bottom face of the lower block is fixed and the top face of the upper block is
    moved downwards.

    ..  pyvista-plot::
        :context:

        >>> boundaries = {
        ...     "fixed": fem.Boundary(field[0], fz=0.0),
        ...     "clamped": fem.Boundary(field[0], fz=mesh.z.max(), skip=(0, 0, 1)),
        ...     "move": fem.Boundary(field[0], fz=mesh.z.max(), skip=(1, 1, 0)),
        ... }
        >>> move = fem.math.linsteps([0, -0.3], num=3)
        >>> step = fem.Step(
        ...     items=[solid, contact],
        ...     ramp={boundaries["move"]: move},
        ...     boundaries=boundaries,
        ... )
        >>> job = fem.Job(steps=[step]).evaluate(verbose=0)

    The number of integration points which are in contact and the penalty stiffness,
    which is estimated from the solid body, are available in the contact object. Both
    faces of the contact zone are used as secondary surfaces.

    ..  pyvista-plot::
        :context:

        >>> contact.results.npoints_in_contact
        32

    ..  pyvista-plot::
        :context:
        :force_static:

        >>> solid.plot("Principal Values of Cauchy Stress").show()

    The contact surfaces may be restricted to the region of interest by masks of the
    points of the mesh. Here, the bottom face of the upper block is the secondary
    surface and the top face of the lower block is the primary surface.

    ..  pyvista-plot::
        :context:

        >>> contact = SolidBodyContact(
        ...     solid,
        ...     mask=np.logical_and(mesh.z > 1.0, mesh.z < 1.1),
        ...     mask_primary=np.isclose(mesh.z, 1.0),
        ... )

    Alternatively, field containers on boundary regions are used as contact surfaces.
    Then, the items for the estimation of the penalty stiffness must be given.

    ..  pyvista-plot::
        :context:

        >>> mask = np.logical_and(mesh.z > 1.0, mesh.z < 1.1)
        >>> secondary = fem.FieldContainer(
        ...     [fem.Field(fem.RegionHexahedronBoundary(mesh, mask=mask), dim=3)]
        ... )
        >>> primary = fem.FieldContainer(
        ...     [fem.Field(
        ...         fem.RegionHexahedronBoundary(mesh, mask=np.isclose(mesh.z, 1.0)),
        ...         dim=3,
        ...     )]
        ... )
        >>> contact = SolidBodyContact(secondary, primary, items=[solid])

    An axisymmetric contact is created on the boundary region of a two-dimensional
    mesh, where the displacement field of the solid body is an axisymmetric field. The
    rotation axis is the first axis of the mesh, i.e. a cylinder is placed on top of a
    bigger cylinder if both blocks are stacked along the first axis.

    ..  pyvista-plot::
        :context:

        >>> bottom = fem.Rectangle(a=(0, 0), b=(1, 1), n=(3, 5))
        >>> top = fem.Rectangle(a=(1.02, 0), b=(1.62, 0.7), n=(3, 4))
        >>> mesh = fem.MeshContainer([bottom, top], merge=True).stack()
        >>>
        >>> field = fem.FieldContainer(
        ...     [fem.FieldAxisymmetric(fem.RegionQuad(mesh), dim=2)]
        ... )
        >>> solid = fem.SolidBody(umat=fem.NeoHooke(mu=1.0, bulk=50.0), field=field)
        >>>
        >>> contact = SolidBodyContact(solid)
        >>> type(contact.field[0]).__name__
        'FieldAxisymmetric'

    See Also
    --------
    felupe.ContactRigidPlane : A node-to-surface contact with a rigid plane.
    felupe.ContactRigidCylinder : A node-to-surface contact with a rigid cylinder.
    felupe.MultiPointContact : A frictionless point-to-rigid (wall) contact.
    """

    def __init__(
        self,
        field,
        field_primary=None,
        items=None,
        penalty=None,
        penalty_scale=10.0,
        smoothing=None,
        two_pass=False,
        max_distance=None,
        candidates=8,
        tolerance=0.1,
        facing=0.1,
        self_contact=False,
        geometric_stiffness=True,
        mask=None,
        mask_primary=None,
        friction=0.0,
        elastic_slip=None,
        penalty_tangential=None,
        symmetric=False,
    ):
        if not friction >= 0:
            raise ValueError("The friction coefficient must not be negative.")

        if penalty_tangential is not None and not penalty_tangential > 0:
            raise ValueError("The tangential penalty stiffness must be positive.")

        if elastic_slip is not None and not elastic_slip > 0:
            raise ValueError("The elastic slip must be positive.")

        if penalty_tangential is not None and elastic_slip is not None:
            raise ValueError(
                "Either `penalty_tangential` or `elastic_slip` may be given, not both."
            )

        bodies = [field] if field_primary is None else [field, field_primary]

        # the contact surfaces, i.e. field containers on boundary regions. for a solid
        # body, the boundary region is created on its region
        field, cells = contact_surface(bodies[0], mask=mask)
        field_primary, cells_primary = field, cells

        if len(bodies) > 1 or mask_primary is not None:
            field_primary, cells_primary = contact_surface(
                bodies[-1], mask=mask_primary
            )

        # the given solid bodies are used to estimate the penalty stiffness
        if items is None:
            solids = [b for b in bodies if not isinstance(b, FieldContainer)]
            items = list({id(solid): solid for solid in solids}.values()) or None

        self.field = field
        self.field_primary = field_primary
        self.items = items

        self.penalty = penalty
        self.penalty_scale = penalty_scale
        self.two_pass = two_pass
        self.candidates = candidates
        self.tolerance = tolerance
        self.facing = facing
        self.self_contact = self_contact
        self.geometric_stiffness = geometric_stiffness
        self.friction = friction
        self.penalty_tangential = penalty_tangential
        self.symmetric = symmetric

        if items is None and penalty is None:
            raise ValueError(
                "Either solid bodies, `items` or `penalty` must be given to estimate "
                "the penalty stiffness."
            )

        # two different solid bodies, which have no cell in common, are different
        # bodies, even if they share points (e.g. a bonded interface)
        separate = (
            cells is not None
            and cells_primary is not None
            and disjoint_cells(cells, cells_primary)
        )

        # the cells of the solid bodies identify the connected bodies of the mesh. the
        # cells of a boundary region are used if no solid body is given
        cells = [
            surface[0].region.mesh.cells if c is None else c
            for surface, c in [(field, cells), (field_primary, cells_primary)]
        ]

        self.pairs = [
            ContactSurfacePair(
                field,
                field_primary,
                weight=0.5 if two_pass else 1.0,
                cells=cells,
                separate=separate,
            )
        ]

        # the labels of the bodies are shared by both passes, i.e. the roles of the
        # surfaces (and of their labels) are exchanged for the second pass
        if two_pass:
            labels = self.pairs[0].labels[::-1]
            self.pairs.append(
                ContactSurfacePair(field_primary, field, weight=0.5, labels=labels)
            )

        self.size = self.pairs[0].size

        # all faces of both contact surfaces belong to the same body: the contact search
        # discards every face-pair and hence no contact is ever detected
        pair = self.pairs[0]
        if not self_contact and len(np.union1d(pair.body, pair.body_primary)) == 1:
            warnings.warn(
                "All faces of both contact surfaces belong to the same body of the "
                "mesh, hence no contact will be detected. Use `self_contact=True` to "
                "consider face-pairs which belong to the same body."
            )

        self.smoothing = smoothing
        if smoothing is None:
            self.smoothing = 1e-2 * self.size

        # the maximum penetration of the last converged state. the penetration of a
        # converged state is a small fraction of a face, hence a search depth of one
        # face covers the expected penetrations. a deeper search detects opposed faces
        # which are not able to touch, e.g. the free outer face of the secondary body
        # and the back face of the primary body, as deeply penetrated ones. a large
        # increment is detected by the crossing criterion of the contact search
        self.max_distance = max_distance
        if max_distance is None:
            self.max_distance = 1.0 * self.size

        # the tangential penalty stiffness is proportional to the contact pressure,
        # unless a constant tangential penalty stiffness is given
        self.elastic_slip = elastic_slip
        if elastic_slip is None and penalty_tangential is None:
            self.elastic_slip = 1e-2 * self.size

        if self_contact:
            self._check_self_contact()

        self.assemble = Assemble(vector=self._vector, matrix=self._matrix)
        self.results = Results()
        self.results.gap = []
        self.results.pressure = []
        self.results.shear = []
        self.results.slip = []
        self.results.npoints_in_contact = 0

        # the state variables, i.e. the deformed coordinates of the points of the mesh
        # of the last converged increment (used by the crossing criterion of the
        # contact search) and the anchors of the integration points of the friction
        # (no integration point is in contact initially)
        self.results.statevars = {
            "points": self.field.region.mesh.points + self.field[0].values,
        }

        if self.friction > 0:
            self.results.statevars["face"] = [
                np.full(pair.dV.size, -1) for pair in self.pairs
            ]
            self.results.statevars["coordinates"] = [
                np.zeros((pair.dim - 1, pair.dV.size)) for pair in self.pairs
            ]

        self._kinematics = None
        self._friction = None
        self._state = None
        self._values = None
        self._pattern = None

    def __repr__(self):
        header = "<felupe SolidBodyContact object>"
        penalty = f"  Penalty stiffness: {self.penalty}"
        smoothing = f"  Smoothing: {self.smoothing}"
        contact = f"  Integration points in contact: {self.results.npoints_in_contact}"
        lines = [header, penalty, smoothing, contact]

        if self.friction > 0:
            nslip = sum([0 if s is None else int(s.sum()) for s in self.results.slip])
            lines.insert(3, f"  Friction coefficient: {self.friction}")
            lines.append(f"  Integration points sliding: {nslip}")

        return "\n".join(lines)

    def _check_self_contact(self):
        """Warn if integration points are in contact with their own body in the
        undeformed configuration, i.e. if the maximum distance of the contact search
        exceeds the thickness of a body."""

        pair = self.pairs[0]
        kinematics = pair.kinematics(
            x=pair.field.region.mesh.points,
            max_distance=self.max_distance,
            candidates=self.candidates,
            tolerance=self.tolerance,
            facing=self.facing,
            self_contact=True,
        )
        pair.face[:] = -1

        if kinematics is not None:
            depth = -kinematics["gap"].min()
            warnings.warn(
                f"{len(kinematics['gap'])} integration points are in self-contact in "
                f"the undeformed configuration (maximum penetration {depth:.3g}). The "
                f"maximum distance of the contact search ({self.max_distance:.3g}) "
                "probably exceeds the thickness of a body, i.e. the opposite faces of a "
                "body are detected as penetrated ones. Decrease `max_distance`."
            )

    def checkpoint(self):
        """Return a checkpoint of the state of the contact search.

        Returns
        -------
        dict
            A dict with copies of the faces of the primary surface, to which the
            integration points of the secondary surface are assigned by the last
            evaluation (for each surface pair), of the state variables of the friction
            and of the results of the contact, i.e. the gaps, the contact pressures,
            the tangential tractions, the sliding integration points and the number of
            integration points in contact.

        Notes
        -----
        The assigned faces of the last evaluation are used by the contact search of the
        next evaluation: an integration point is kept on its face as long as its
        projection is located inside this face (hysteresis). This state is modified by
        the iterations of the Newton-Raphson method. On a cutback of the
        :class:`~felupe.CutbackPlugin`, the checkpoint of the last converged increment
        is restored, i.e. the contact search of the next attempt doesn't start with the
        faces of the failed attempt.

        The state variables (the deformed coordinates of the last converged increment,
        which are used by the crossing criterion of the contact search, and the anchors
        of the integration points of the friction) are only updated after a converged
        increment. They are included in the checkpoint, because a
        cutback restores the last converged increment of the checkpoint, which is not
        necessarily the last converged increment of the Newton-Raphson method.

        The penalty stiffness is not included in the checkpoint, i.e. an estimated
        penalty stiffness is kept constant.

        See Also
        --------
        felupe.CutbackPlugin : A cutback of the increment of failed substeps.
        """

        return {
            "faces": [pair.face.copy() for pair in self.pairs],
            "statevars": copy_statevars(self.results.statevars),
            "gap": list(self.results.gap),
            "pressure": list(self.results.pressure),
            "shear": list(self.results.shear),
            "slip": list(self.results.slip),
            "npoints_in_contact": self.results.npoints_in_contact,
        }

    def restore(self, checkpoint):
        """Restore a checkpoint of the state of the contact search inplace.

        Parameters
        ----------
        checkpoint : dict
            A dict with the checkpoint of the state of the contact search, see
            :meth:`checkpoint`.

        Notes
        -----
        The cached contact kinematics, the trial state variables of the friction, the
        assembled force vector and the assembled stiffness matrix belong to the
        evaluation before the restore and are reset, i.e. the contact kinematics are
        re-evaluated on the next assembly.
        """

        for pair, face in zip(self.pairs, checkpoint["faces"]):
            pair.face[:] = face

        self.results.statevars = copy_statevars(checkpoint["statevars"])
        self.results._statevars = None

        self.results.gap = list(checkpoint["gap"])
        self.results.pressure = list(checkpoint["pressure"])
        self.results.shear = list(checkpoint["shear"])
        self.results.slip = list(checkpoint["slip"])
        self.results.npoints_in_contact = checkpoint["npoints_in_contact"]

        self.results.force = None
        self.results.stiffness = None

        self._kinematics = None
        self._friction = None
        self._values = None

    def pressure(self, gap):
        r"""Return the contact pressure and its derivative w.r.t. the gap, evaluated by
        a regularized penalty law, see Eq. :eq:`contact-pressure`.

        Parameters
        ----------
        gap : ndarray
            The gap between the contact surfaces.

        Returns
        -------
        pressure : ndarray
            The contact pressure.
        dpressure : ndarray
            The derivative of the contact pressure w.r.t. the gap.
        """

        penalty, smoothing = self.penalty, self.smoothing

        pressure = np.zeros_like(gap)
        dpressure = np.zeros_like(gap)

        if smoothing > 0:
            closed = gap <= -smoothing
            transition = np.logical_and(gap > -smoothing, gap < 0)

            g = gap[transition]
            pressure[transition] = penalty * g**2 / (2 * smoothing)
            dpressure[transition] = penalty * g / smoothing

            pressure[closed] = -penalty * (gap[closed] + smoothing / 2)
        else:
            closed = gap < 0
            pressure[closed] = -penalty * gap[closed]

        dpressure[closed] = -penalty

        return pressure, dpressure

    def tangential_penalty(self, pressure, dpressure):
        r"""Return the tangential penalty stiffness of the friction and its derivative
        w.r.t. the gap, see Eq. :eq:`friction-penalty`.

        Parameters
        ----------
        pressure : ndarray
            The contact pressure.
        dpressure : ndarray
            The derivative of the contact pressure w.r.t. the gap.

        Returns
        -------
        stiffness : ndarray
            The tangential penalty stiffness as tangential traction per unit elastic
            slip.
        dstiffness : ndarray
            The derivative of the tangential penalty stiffness w.r.t. the gap.
        """

        if self.penalty_tangential is not None:
            stiffness = np.full_like(pressure, self.penalty_tangential)
            return stiffness, np.zeros_like(pressure)

        # for an infinite friction coefficient, the tangential penalty stiffness is
        # evaluated with a friction coefficient of one
        mu = self.friction if np.isfinite(self.friction) else 1.0

        stiffness = mu * pressure / self.elastic_slip
        dstiffness = mu * dpressure / self.elastic_slip

        # the tangential penalty stiffness is limited by the normal penalty stiffness
        limited = stiffness > self.penalty
        stiffness[limited] = self.penalty
        dstiffness[limited] = 0.0

        return stiffness, dstiffness

    def update_penalty(self):
        r"""Estimate and update the penalty stiffness from the mean stiffness of the
        degrees of freedom on the contact surfaces, see Eq. :eq:`contact-penalty`.

        Returns
        -------
        float
            The estimated penalty stiffness.
        """

        pair = self.pairs[0]
        diagonal = self._diagonal()

        surfaces = [
            (pair.points, pair.area),
            (pair.points_primary, pair.area_primary),
        ]

        penalty = []
        for points, area in surfaces:
            # the points of a bonded interface carry the stiffness of both bodies, e.g.
            # of a rubber part and of a metal part, i.e. they are skipped
            selected = own_points(points, pair.interface)
            stiffness = np.abs(diagonal[pair.dof[selected].ravel()]).mean()
            penalty.append(stiffness * len(points) / area)

        self.penalty = self.penalty_scale * min(penalty)

        return self.penalty

    def _diagonal(self):
        """Return the sum of the diagonal entries of the stiffness matrices of the
        items, given for the degrees of freedom of the mesh of the contact surfaces. The
        dual fields of items with mixed fields are condensed on the points of the
        contact surfaces, see :func:`condensed_diagonal`."""

        pair = self.pairs[0]
        ndof = pair.ndof
        diagonal = np.zeros(ndof)

        # the degrees of freedom of the points of the contact surfaces
        points = np.union1d(pair.points, pair.points_primary)
        dof = pair.dof[points].ravel()

        for item in self.items:
            stiffness = item.results.stiffness

            if stiffness is None:
                stiffness = item.assemble.matrix()

            if item.assemble.multiplier is not None:
                stiffness = stiffness * item.assemble.multiplier

            values = stiffness.diagonal()
            size = min(len(values), ndof)
            diagonal[:size] += values[:size]

            # the dual fields of a mixed-field formulation are condensed, i.e. the
            # volumetric part of the stiffness is included for a nearly incompressible
            # material on mixed fields
            diagonal[dof] -= condensed_diagonal(stiffness, ndof, dof)

        return diagonal

    def _extract(self, field=None, parallel=False):
        """Evaluate and cache the contact kinematics of all surface pairs, together
        with the tangential tractions of the friction and the trial state variables.
        The flag ``parallel`` activates the threaded tree-query of the contact search.
        The cache is re-evaluated for new displacements and for new (converged) state
        variables."""

        if field is not None:
            self.field = field

        values = self.field[0].values
        self.field_primary[0].values = values

        if (
            self._kinematics is not None
            and np.array_equal(self._values, values)
            and self._state is self.results.statevars
        ):
            return self._kinematics

        if self.penalty is None:
            self.update_penalty()

        x = self.field.region.mesh.points + values

        self._kinematics = [
            pair.kinematics(
                x=x,
                max_distance=self.max_distance,
                candidates=self.candidates,
                tolerance=self.tolerance,
                facing=self.facing,
                self_contact=self.self_contact,
                workers=-1 if parallel else 1,
                x_converged=self.results.statevars["points"],
            )
            for pair in self.pairs
        ]
        self._values = values.copy()
        self._state = self.results.statevars

        # the trial state variables, which are taken as the state variables after a
        # converged increment (the friction adds its anchors)
        self.results._statevars = {"points": x}

        self.results.gap = [
            None if kin is None else kin["gap"] for kin in self._kinematics
        ]
        self.results.pressure = [
            None if kin is None else self.pressure(kin["gap"])[0]
            for kin in self._kinematics
        ]
        self.results.npoints_in_contact = sum(
            [0 if kin is None else len(kin["gap"]) for kin in self._kinematics]
        )

        self._friction = [None] * len(self.pairs)

        if self.friction > 0:
            self._evaluate_friction(x)

        self.results.shear = [
            None if fr is None else -fr["traction"] for fr in self._friction
        ]
        self.results.slip = [
            None if fr is None else fr["slide"] for fr in self._friction
        ]

        return self._kinematics

    def _evaluate_friction(self, x):
        """Evaluate the tangential tractions of the friction by a return mapping from
        the converged state variables and store the trial state variables. These are
        taken as the state variables after a converged increment."""

        statevars = self.results.statevars
        faces, coordinates = [], []

        for i, (pair, kin) in enumerate(zip(self.pairs, self._kinematics)):
            face = np.full(pair.dV.size, -1)
            xi = np.zeros((pair.dim - 1, pair.dV.size))

            if kin is not None:
                pressure, dpressure = self.pressure(kin["gap"])

                self._friction[i] = fr = pair.friction(
                    kinematics=kin,
                    statevars={
                        "points": statevars["points"],
                        "face": statevars["face"][i],
                        "coordinates": statevars["coordinates"][i],
                    },
                    x=x,
                    pressure=pressure,
                    dpressure=dpressure,
                    stiffness=self.tangential_penalty(pressure, dpressure),
                    friction=self.friction,
                )

                face[kin["point"]] = fr["face"]
                xi[:, kin["point"]] = fr["coordinates"]

            faces.append(face)
            coordinates.append(xi)

        self.results._statevars = {
            "points": x,
            "face": faces,
            "coordinates": coordinates,
        }

    def _vector(self, field=None, parallel=False, resize=None):
        """Assemble the sparse contact force vector. The vectors of the face-pairs of
        all surface pairs are summed up at once."""

        kinematics = self._extract(field=field, parallel=parallel)

        values, dofs = [], []
        for pair, kin, fr in zip(self.pairs, kinematics, self._friction):
            if kin is not None:
                vector = pair.vector(kin, -self.pressure(kin["gap"])[0])

                if fr is not None:
                    vector += pair.vector_friction(kin, fr)

                values.append(vector)
                dofs.append(pair.dofs(kin))

        return self._assemble_vector(values, dofs, resize=resize)

    def _assemble_vector(self, values, dofs, resize=None):
        """Sum up the force vectors of the face-pairs of all surface pairs at once and
        store the assembled sparse vector in the results."""

        ndof = self.pairs[0].ndof
        dtype = self.field[0].values.dtype

        if values:
            force = sparse_vector(
                np.concatenate(values, axis=-1),
                np.concatenate(dofs),
                size=ndof,
                dtype=dtype,
            )
        else:
            force = csr_matrix((ndof, 1), dtype=dtype)

        if resize is not None:
            force.resize(*resize.shape)

        self.results.force = force

        return force

    def _assemble_matrix(self, values, dofs, resize=None):
        """Sum up the stiffness matrices of the face-pairs of all surface pairs at once
        and store the assembled sparse matrix in the results. The sparsity pattern is
        re-used as long as the face-pairs in contact don't change."""

        ndof = self.pairs[0].ndof
        dim = self.pairs[0].dim
        dtype = self.field[0].values.dtype

        if values:
            # the face-pairs of contact surfaces with different cell types have different
            # numbers of degrees of freedom
            values, dofs = pad(values, dofs, dim)
            dofs = np.concatenate(dofs)

            # the face-pairs in contact are often unchanged between the iterations of
            # the Newton-Raphson method, then the sparsity pattern is re-used
            if self._pattern is None or not np.array_equal(self._pattern[0], dofs):
                self._pattern = (dofs, sparsity_pattern(dofs, ndof, dim))

            stiffness = sparse_matrix(
                np.concatenate(values, axis=-1), self._pattern[1], dim, dtype=dtype
            )
        else:
            stiffness = csr_matrix((ndof, ndof), dtype=dtype)

        if resize is not None:
            stiffness.resize(*resize.shape)

        self.results.stiffness = stiffness

        return stiffness

    def _matrix(self, field=None, parallel=False, resize=None):
        """Assemble the sparse contact stiffness matrix. The matrices of the face-pairs
        of all surface pairs are summed up at once by a sparsity pattern, which is
        re-used as long as the face-pairs in contact don't change."""

        kinematics = self._extract(field=field, parallel=parallel)

        values, dofs = [], []
        for pair, kin, fr in zip(self.pairs, kinematics, self._friction):
            if kin is not None:
                pressure, dpressure = self.pressure(kin["gap"])
                matrix = pair.matrix(
                    kin, -pressure, -dpressure, geometric=self.geometric_stiffness
                )

                if fr is not None:
                    matrix += pair.matrix_friction(
                        kin,
                        fr,
                        geometric=self.geometric_stiffness,
                        symmetric=self.symmetric,
                    )

                values.append(matrix)
                dofs.append(pair.dofs(kin))

        return self._assemble_matrix(values, dofs, resize=resize)
