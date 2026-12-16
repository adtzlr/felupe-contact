# Changelog
All notable changes to this project will be documented in this file. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.6.1] - 2026-12-16

### Added
- Added a section about the Nitsche contact to the how-to guide *Penalty Stiffness and Convergence*. The gap of a converged state of a Nitsche contact is given by the discretization error of the normal stress on the contact surface, divided by the Nitsche parameter. A small `penalty_scale` may lead to a visible air gap, because a compressive normal stress transmits a contact pressure across a small positive gap. In contrast to a penalty contact, a smaller `penalty_scale` is not a reliable remedy for a Newton-Raphson method which doesn't converge, a cutback is recommended instead. A larger `smoothing` doesn't smooth the discretization error of the normal stress. The accuracy depends on a locking-free formulation and a refined mesh in the contact zone.

### Changed
- The estimated parameters of a contact of an axisymmetric solid body on the rotation axis are evaluated without the faces on the rotation axis: the characteristic size of the faces (the default smoothing and elastic slip), the estimated penalty stiffness of `SolidBodyContact` and the stiffness of the bodies of `SolidBodyContactNitsche` (the Nitsche parameter and the weights of a two-pass contact). The points of these faces, which are not located on any other face, are not points of the contact surfaces anymore.

### Fixed
- The faces on the rotation axis of an axisymmetric solid body, i.e. all points of a face are located at `R = 0`, are removed from the contact surfaces which are created on the region of the solid body by `SolidBodyContact` and `SolidBodyContactNitsche`. These faces are located inside the solid of revolution, i.e. the material is connected across the rotation axis and a contact is not possible. Their differential area `dA = 2 π R dS` was already zero, but the deformation gradient tensor of `SolidBodyContactNitsche` was evaluated at all integration points of the contact surfaces, which led to a `RuntimeWarning` (`invalid value encountered in divide`) by the circumferential stretch `1 + u_R / R` at `R = 0`. Faces which touch the rotation axis by a single point are kept, i.e. a contact on the rotation axis is still possible at such a point. Their integration points are located at `R > 0`. A given field container on a boundary region is used as it is.

## [0.6.0] - 2026-12-16

### Added
- Added the support of solid bodies with mixed fields to `SolidBodyContactNitsche`, e.g. a `NearlyIncompressible` material or a `ThreeFieldVariation` on `FieldsMixed`, for all combinations of the displacement field and the (scalar) dual fields of FElupe: Q1/P0, Q2/P0, Q2/Q1, P2/P1 and MINI, in three dimensions, plane strain and axisymmetric. The stress tensor is evaluated by the material model of the solid body with the deformation gradient tensor and the dual fields (e.g. the pressure and the volume ratio) at the same integration points of the contact surface, like in the solid body. The dual fields are interpolated by the shape functions of their (dual) cells at the coordinates of the integration points within the reference domain of the cells of the mesh. The dual fields are added to the field container of the contact and the contact stiffness matrix contains the change of the contact tractions w.r.t. the dual fields, also with friction. Field containers which are merged by `felupe.field.merge()` are supported, i.e. the dual fields are mapped to their slots in the top-level field container.
- Added the methods `SurfaceStress.interpolate()`, `SurfaceStress.columns()` and `SurfaceStress.dofs_dual()`.

### Changed
- The change of the traction vector `SurfaceStress.variation()` and the stiffness matrices `SurfaceStress.matrix()` and `SurfaceStress.matrix_friction()` contain the columns of the dual fields of a solid body with mixed fields.

## [0.5.0] - 2026-12-16

### Added
- Added Coulomb friction to `SolidBodyContactNitsche` by the new arguments `friction` and `penalty_tangential`. The trial tangential contact traction contains the tangential part of the traction vector of the solid body, like the contact pressure contains its normal component, i.e. `t_T = Proj(λ_T - γ_T e)` on the Coulomb limit `μ p_N` of the Nitsche contact pressure. The elastic slip `e` is evaluated w.r.t. the anchors of the friction of `SolidBodyContact`, i.e. a sticking contact zone does not creep under a constant load. The elastic slip of a sticking integration point is given by the discretization error of the stress at the contact surface, i.e. it doesn't grow with the tangential contact traction, and a homogeneous stress state on matching meshes is reproduced exactly (patch test), independent of the Nitsche parameters. The tangential Nitsche parameter `γ_T` is the Nitsche parameter by default. The consistent stiffness matrix contains the change of the tangential stress of the solid body and the change of the Coulomb limit. The tangential contact tractions and the sliding integration points are stored in `results.shear` and `results.slip`, the anchors are stored in the state variables and they are restored on a cutback.
- Added the methods `ContactSurfacePair.variations_slip()` and `ContactSurfacePair.variations_friction()`, i.e. the change of the elastic slip and the change of the tangential traction of the return mapping, which are shared by the friction of `SolidBodyContact` and `SolidBodyContactNitsche`, and the argument `stress` of `ContactSurfacePair.friction()`.
- Added the argument `vector` of `SurfaceStress.variation()`, which returns the change of the traction vector instead of its normal component, and the method `SurfaceStress.matrix_friction()`.

### Changed
- The contact surfaces of `SolidBodyContactNitsche` may be of different cell types, like the contact surfaces of `SolidBodyContact`, e.g. the quads of a mesh of hexahedrons and the triangles of a mesh of tetrahedrons, or a linear and a quadratic mesh. This includes the two-pass contact, the friction and nearly incompressible solid bodies. The stiffness of a body is estimated by its own faces of the contact surfaces and faces of different cell types are never shared by both contact surfaces. The stiffness matrices of the face-pairs of different sizes, e.g. the matrices of both passes which are given for the degrees of freedom of the cells of the secondary surface and of the faces of the primary surface, are padded with zeros to the largest size before they are assembled by a single sparsity pattern.
- The fraction of the increment after the first contact of an integration point, which comes into contact within an increment (`ContactSurfacePair.anchors()`), is zero for a positive gap. An integration point of a Nitsche contact may be in contact at a small positive gap, which would lead to a division by zero for a gap which is equal to the converged gap. The friction of `SolidBodyContact` is not affected, because its integration points in contact penetrate the primary surface.

## [0.4.0] - 2026-12-16

### Added
- Added the support of the boundary regions of the MINI elements of FElupe v12.6 for `SolidBodyContact` and `SolidBodyContactNitsche`: `RegionTriangleMINIBoundary` and `RegionTetraMINIBoundary`. The contact surfaces of a solid body on a `RegionTriangleMINI` or on a `RegionTetraMINI` are created on these boundary regions, e.g. for a (nearly) incompressible material on `FieldsMixed`. The cells of a boundary region keep their bubble point, but the shape function of the bubble point is zero on the faces, i.e. the faces are linear lines or triangles. They are integrated like the faces of linear triangles or tetrahedrons (two integration points per edge, three integration points per triangle). The scale of the bubble function (`bubble_multiplier`) is taken from the region of the solid body.

### Changed
- Require FElupe v12.6 or later.

## [0.3.1] - 2026-12-15

### Changed
- The contact surfaces of `SolidBodyContact` may be of different cell types, e.g. the quads of a mesh of hexahedrons and the triangles of a mesh of tetrahedrons, or a linear and a quadratic mesh. The element formulations of the faces of both contact surfaces were already evaluated independently, only the meshes of both contact surfaces must be of the same dimension now. The bodies are created on their own regions and their fields are merged by `felupe.field.merge()`. `SolidBodyContactNitsche` still requires contact surfaces of the same cell type.

## [0.3.0] - 2026-12-15

### Added
- Added the support of the boundary regions of triangles and tetrahedrons of FElupe v12.5 for `SolidBodyContact` and `SolidBodyContactNitsche`, with linear and quadratic shape functions: `RegionTriangleBoundary`, `RegionQuadraticTriangleBoundary`, `RegionTetraBoundary` and `RegionQuadraticTetraBoundary`. The contact surfaces of a solid body on a `RegionTriangle`, `RegionQuadraticTriangle`, `RegionTetra` or `RegionQuadraticTetra` are created on these boundary regions. The faces of a boundary region of tetrahedrons are (linear or quadratic) triangles, the faces of a boundary region of triangles are (linear or quadratic) lines.
- Added the reference domain of a face to `BatchedElement`: the unit triangle for the faces of tetrahedrons and the range `[-1, 1]` for all other faces, see the new attributes `simplex` and `center` and the new methods `samples()`, `inside()` and `clip()`. The contact search (the initial guess and the range of the closest-point projection, the valid projections and the bounds of the faces) and the friction (the relocation of the anchors) are evaluated on the reference domain of the faces. The control points of a triangle are the control points of a triangular Bézier patch.
- Added the quadrature rules of the boundary regions of triangles and tetrahedrons which are created for a solid body: at least as many integration points per face as points per face, i.e. two (linear) or three (quadratic) integration points per edge of a triangle and three (linear) or seven (quadratic) integration points per face of a tetrahedron. The default quadrature rules of FElupe use a single integration point per face of a linear cell.
- Added an example with quadratic tetrahedrons.

### Changed
- Require FElupe v12.5 or later.
- The characteristic size of the faces of a contact surface (the default of `max_distance`, `smoothing` and `elastic_slip`) is the edge length of a face for triangles too, i.e. the square root of twice the area of a triangle.

## [0.2.1] - 2026-12-12

### Fixed
- Fixed the estimate of the penalty stiffness of `SolidBodyContact` and of the stiffness of the bodies of `SolidBodyContactNitsche` for items with mixed fields, e.g. a `SolidBody` with `NearlyIncompressible` on `FieldsMixed`. The estimate was based on the diagonal entries of the stiffness matrix of the displacement field, which does not contain the volumetric part of the stiffness of a mixed-field formulation. The penalty stiffness was too small by about the ratio of the shear modulus to the bulk modulus (about 845 times in the example of #26). Now, the dual fields are statically condensed on the degrees of freedom of the points of the contact surfaces, i.e. the diagonal entries of `K_uu - K_ud K_dd^-1 K_du` are used, see the new function `condensed_diagonal()`. With dual fields which are constant per cell, the estimate is equal to the one of `SolidBodyNearlyIncompressible` (#26).

## [0.2.0] - 2026-12-11

### Changed
- Changed the default maximum distance of the contact search (`max_distance`) of `SolidBodyContact` and `SolidBodyContactNitsche` from five times to one times the characteristic size of the faces of the contact surfaces. The former default exceeded the distance of opposed faces which are not able to touch for bodies with only a few cells through their thickness, e.g. the free outer face of a rubber layer and the back face of a thin metal plate. Such a face-pair was detected as a deeply penetrated one and the Newton-Raphson method did not converge (#19).
- Changed the contact search of `SolidBodyContact` and `SolidBodyContactNitsche`: a penetrating integration point must have crossed its face since the last converged increment, i.e. it must have been located in front of the face or penetrated it by less than `max_distance` (crossing criterion). Within an increment, the maximum penetration is enlarged by twice the maximum displacement of the points of the contact surfaces since the last converged increment. A large increment, e.g. the first iteration of a displacement-controlled body which moves rigidly by the whole increment, is detected without a large `max_distance`, while opposed faces which are not able to touch are discarded. The deformed coordinates of the last converged increment are now always stored in the state variables (`points`), also for a frictionless contact.

### Fixed
- Fixed the identification of the bodies of `SolidBodyContact` and `SolidBodyContactNitsche` for two solid bodies which share points, e.g. a rubber part which is bonded to a metal part at a part of its surface. The bodies were the connected bodies of the cells of both solid bodies, i.e. the bonded solid bodies were a single body and their contact required `self_contact=True`. Now, two different solid bodies (without a common cell) are always different bodies and the contact of the free surface of the rubber part with the metal part is detected without self-contact. Faces of different bodies which share points, e.g. the faces at the bonded interface, are neighbours and never in contact. The labels of the bodies are shared by both passes of `two_pass=True`, with exchanged roles of the surfaces (#20).
- Fixed the estimate of the penalty stiffness of `SolidBodyContact` and of the stiffness of the bodies of `SolidBodyContactNitsche` for two solid bodies which share points, e.g. a rubber part which is bonded to a metal part. The points of the bonded interface carry the stiffness of both bodies, i.e. the estimate of the rubber surface contained the stiffness of the metal and the penalty stiffness was too large (about seven times in the example of #23). The points which are shared by faces of different bodies are now skipped, i.e. the penalty stiffness is estimated from the softer body. The bonded rubber-metal part converges with `two_pass=True` and with `SolidBodyContactNitsche`. The coincident faces of the bonded interface are not counted as shared faces of the contact surfaces of `SolidBodyContactNitsche`, which raised a warning (#23).

## [0.1.1] - 2026-11-30

### Fixed
- Fixed the assembly of the contact force vector and the contact stiffness matrix of `SolidBodyContact` and `SolidBodyContactNitsche` for fields in single precision. Both are now assembled in the data type of the displacement field, they were always assembled in `float64`. The Jacobian of the Newton-Raphson method (the sum of the solid bodies in `float32` and the contact in `float64`) was in `float64`, hence the estimated round-off of the residual forces of FElupe was too small and the Newton-Raphson method stalled for a stiff body in contact (#16).

## [0.1.0] - 2026-11-26

### Added
- Added `SolidBodyContact`.
- Added the methods `SolidBodyContact.checkpoint()` and `SolidBodyContact.restore()`,
  which are used by the `CutbackPlugin` of FElupe (v11.2.0 and later). The faces of the
  primary surface, to which the integration points of the secondary surface are
  assigned, are modified by the iterations of the Newton-Raphson method (hysteresis of
  the contact search). On a cutback, the faces of the last converged increment are
  restored, i.e. the next attempt doesn't start with the faces of the failed attempt.
  The cached kinematics and the assembled force vector and stiffness matrix are reset.
- Added tests which check that `SolidBodyContact` is an item of FElupe
  (`felupe.mechanics.Item`, v11.3.0 and later) and that a large increment, which fails
  without a cutback, is solved with the `CutbackPlugin` and with the `LinesearchPlugin`.
- Added support for two-dimensional problems in `SolidBodyContact`, i.e. for plane
  strain and axisymmetric problems. The faces of a boundary region of a two-dimensional
  mesh are its edges, hence a face is spanned by one instead of two natural element
  coordinates and its outward unit normal vector is its in-plane vector, rotated by
  minus 90 degrees. In 2d, the out-of-plane behaviour must be defined by the type of the
  displacement field: a `FieldPlaneStrain` or a `FieldAxisymmetric` is required and a
  (cartesian) `Field` is rejected. In 3d, only a `Field` is valid.
- Added support for all boundary regions of FElupe in `SolidBodyContact`, i.e. for
  `RegionQuadBoundary`, `RegionQuadraticQuadBoundary`, `RegionBiQuadraticQuadBoundary`,
  `RegionHexahedronBoundary`, `RegionQuadraticHexahedronBoundary` and
  `RegionTriQuadraticHexahedronBoundary`. The contact was limited to boundary regions of
  hexahedron meshes, i.e. to bilinear quad faces.
- Added `felupe_contact._element.BatchedElement`, which evaluates the shape functions of
  an element of FElupe and their first and second partial derivatives for a batch of
  natural element coordinates. The elements of FElupe evaluate their shape functions at
  a single point, the closest-point projection requires them at an individual point per
  face-pair. The shape functions are expanded exactly in the monomials of a polynomial
  basis on initiation and the expansion is verified, hence no shape functions are
  re-implemented.
- Added `felupe_contact._element.face_element()`, which returns the element formulation
  of the faces of a boundary region along with the indices of the points of a face
  within the points of a cell of the boundary region.
- Added `ContactSurfacePair.variations_gap()`, which returns the variation of the gap.
  It is used by both the vector- and the matrix-assembly.
- Added the examples Ex. 4 (plane strain), Ex. 5 (axisymmetric) and Ex. 6 (a boundary
  region with quadratic faces).
- Added the arguments `facing` and `self_contact` to `SolidBodyContact`. A face-pair is
  only considered by the contact search if the outward unit normal vectors of both faces
  are opposed and if both faces belong to different bodies of the mesh. This makes it
  possible to use all faces on the outline of a mesh as contact surfaces, i.e. without
  restricting the boundary regions to the region of interest.
- Added a test suite in `tests/`, which covers the package by 100%.
- Added a mode of `SolidBodyContact` which works with solid bodies directly, e.g.
  `SolidBodyContact(solid)` or `SolidBodyContact(solid_a, solid_b)`. The boundary region
  is created for the region of the displacement field of a solid body by the dict
  `felupe_contact._boundary.BOUNDARY_REGIONS` (region -> boundary region, e.g.
  `RegionHexahedron` -> `RegionHexahedronBoundary`) with a displacement field of the
  same type, whose values are linked to the solid body. All faces on the outline of the
  mesh are used, or the faces within the new arguments `mask` and `mask_primary`. A
  field container on the region of a solid body is supported as well. The argument
  `field_primary` is now optional: if None, the secondary surface is also the primary
  surface. If no `items` are given, the solid bodies are used to estimate the penalty
  stiffness. Field containers on boundary regions are still supported.
- Added `felupe_contact._boundary.boundary_region()` and
  `felupe_contact._boundary.contact_surface()`, which create the contact surfaces of
  the solid bodies.
- Added `BatchedElement.evaluate()`, which evaluates the shape functions and all their
  first and second partial derivatives by a single evaluation of the monomials and a
  single matrix product. The coefficients of the derivatives are stacked on initiation.
- Added `BatchedElement.control_net()`, which returns the transformation of the points
  of a face into the control points of a Bézier patch on an extended range of the
  natural element coordinates. The convex hull of the control points contains the face,
  which gives rigorous bounds of the faces for the contact search.
- Added `ContactSurfacePair.bounds()`, `ContactSurfacePair.candidates()` and
  `ContactSurfacePair.discard()`, the phases of the contact search before the
  closest-point projection, see the changes of the contact search below.
- Added the property `ContactSurfacePair.nneighbours`, the maximum number of faces of
  the primary surface which share a point with a face of the secondary surface.
- Added a warning for self-contact, if integration points are in contact with their own
  body in the undeformed configuration, i.e. if `max_distance` exceeds the thickness of
  a body.
- Added `ContactSurfacePair.dofs()`, `ContactSurfacePair.vector()` and
  `ContactSurfacePair.matrix()`, which return the degrees of freedom and the force
  vectors and stiffness matrices of the face-pairs, and the helpers `sparse_vector()`,
  `sparsity_pattern()` and `sparse_matrix()` for their assembly.
- Added the tests `tests/test_solidbody_mode.py` and `tests/test_contact_search.py`.
- Added the documentation, which is built by Sphinx (with the PyData theme, like FElupe)
  on Read the Docs. It contains an API reference and a gallery of the examples, which
  are run by Sphinx-Gallery. The documentation was configured in `.readthedocs.yaml` but
  its source in `docs/` was missing.
- Added the first version of the content of the documentation, which presents
  felupe-contact as an extension package for FElupe: the landing page compares the
  contact formulations of FElupe and felupe-contact, a *Getting Started* guide adds a
  contact to a FElupe-script step by step and the *How-To* guides explain the definition
  of the contact surfaces, plane strain and axisymmetric contact, the penalty stiffness
  and the convergence (incl. the `CutbackPlugin` and the `LinesearchPlugin` of FElupe)
  and the contact results. The API reference lists the related classes of FElupe.
- Added a `README.md`, which is required by the package metadata, a contribution guide
  `CONTRIBUTING.md`, a code of conduct `CODE_OF_CONDUCT.md`, a `CITATION.cff` and issue
  templates for bug reports and enhancement suggestions, like in FElupe.
- Added the linting and the formatting of the code by ruff with the rules of FElupe,
  configured in `pyproject.toml`. The checks are run locally by the hooks of pre-commit
  (`.pre-commit-config.yaml`) and by the workflow `lint.yml` for each pull request.
- Added the examples of the docstrings to the tests, i.e. `pytest` runs the tests in
  `tests/` and the doctests in `src/felupe_contact`, configured in `pyproject.toml`. The
  plots of the examples are rendered off-screen and the examples are run in a temporary
  directory, see `conftest.py` (like FElupe). The code-examples of the documentation are
  tested as doctests of the rst-files in `docs/`, i.e. they are also tested with the
  development version of FElupe.
- Added the tox-environment `main`, which runs the tests with the development version
  of FElupe, i.e. with its `main` branch. The workflow `upload-codecov.yml` runs it for
  Python 3.14 after the tests with the latest release of FElupe, i.e. changes of the API
  of FElupe are detected before they are released.
- Added optional Coulomb friction to `SolidBodyContact` by the friction coefficient
  `friction` (default is 0.0, i.e. frictionless; `np.inf` prevents sliding). The
  tangential tractions are evaluated by a return mapping from the last converged
  increment with an elastic (penalty) stick, like the friction of `ContactRigidPlane` of
  FElupe. The anchor (stick point) of an integration point is a material point of the
  primary surface, i.e. it moves with the primary surface. It is transferred to the
  current face if the integration point slides over an edge of a face, and an
  integration point which comes into contact within an increment is anchored at the
  (interpolated) point of first contact. The tangential traction acts on the integration
  point of the secondary surface and, equal and opposite, on the projected point of the
  primary surface. The consistent stiffness matrix contains the change of the normal
  vector, of the projected point and of the contact pressure. It is not symmetric, its
  symmetric part is used with `symmetric=True`.
- Added the arguments `elastic_slip` and `penalty_tangential` to `SolidBodyContact`.
  The tangential penalty stiffness is proportional to the contact pressure, i.e. a
  sticking integration point starts to slide at the allowable elastic slip (default is
  one percent of the characteristic size of the faces), and it is limited by the normal
  penalty stiffness. Hence, the tangential stiffness vanishes smoothly at the boundary
  of a contact zone and it is not overestimated for large penetrations in the first
  iterations of an increment. Alternatively, a constant tangential penalty stiffness is
  given by `penalty_tangential`. Both are evaluated by
  `SolidBodyContact.tangential_penalty()`.
- Added the state variables of the friction to `SolidBodyContact.results.statevars`
  (the anchors and the deformed coordinates of the last converged increment). The trial
  state variables are accepted after a converged increment by FElupe, see
  `felupe.mechanics.Results.update_statevars()`, and they are included in
  `SolidBodyContact.checkpoint()` and restored by `SolidBodyContact.restore()`, i.e. on
  a cutback of the `CutbackPlugin`. The tangential tractions and the mask of the sliding
  integration points are stored in `SolidBodyContact.results.shear` and
  `SolidBodyContact.results.slip`.
- Added `ContactSurfacePair.anchors()`, `ContactSurfacePair.relocate()`,
  `ContactSurfacePair.friction()`, `ContactSurfacePair.vector_friction()` and
  `ContactSurfacePair.matrix_friction()`, which evaluate the friction of the face-pairs.
  The anchors of sliding integration points are relocated exactly, i.e. the tangential
  tractions are reproduced at the beginning of the next increment.
- Added the tests `tests/test_friction.py` (incl. the tangent of the force vector for
  all boundary regions, gross sliding on a stiff base with a tangential force of the
  friction coefficient times the normal force and a cutback, which gives the same
  result as smaller increments), the how-to guide *Friction* and Ex. 7, a rubber block
  which is moved over a stiff base.
- Added `SolidBodyContactNitsche`, a frictionless contact between the surfaces of solid
  bodies, enforced by Nitsche's method (non-symmetric variant, θ = 0). The contact
  pressure `[λ_N - γ g]_+` contains the normal stress `λ_N = (P N) · n` of the solid
  bodies, evaluated by their material models at the integration points of the contact
  surfaces. Hence, the formulation is consistent: for a homogeneous stress state on
  matching meshes, the gap is zero and the contact pressure is equal to the normal
  stress, independent of the Nitsche parameter (patch test). The contact is created on
  solid bodies (`SolidBody` or `SolidBodyNearlyIncompressible` with the cell-wise
  constant pressure), it supports three-dimensional, plane strain and axisymmetric
  problems, all boundary regions of FElupe and material models with state variables,
  which are evaluated at the integration points of the contact surfaces and updated
  after a converged increment. The consistent stiffness matrix contains the elasticity
  tensors of the material models w.r.t. the displacements of all points of the cells of
  the faces. It is not symmetric.
- Added the weighted two-pass evaluation of `SolidBodyContactNitsche` (default). The
  contact is evaluated on both surfaces of a contact zone with the stress of each body
  on its own surface, and the contact tractions of an integration point of the body `b`,
  which is projected on the body `b̄`, are weighted by `k_b̄ / (k_b + k_b̄)`, where `k` is
  the stiffness of a body (the estimate of the penalty stiffness, evaluated per body).
  Both weights of a contact zone sum up to one, i.e. the formulation stays consistent.
  For equal bodies, both weights are one half; for a rubber body on a stiff body, the
  stress of the rubber body is used. The unweighted (unbiased) two-pass formulation
  failed to converge for a stiffness ratio of 1000, because the contact pressure of the
  stiff body requires a much higher Nitsche parameter. The Nitsche parameter is
  estimated from the softest body.
- Added the regularization of the contact pressure of `SolidBodyContactNitsche` w.r.t.
  the effective penetration `s = λ_N / γ - g`. The contact pressure is exact for
  `s ≥ δ`, the regularization causes a penetration of at most `4 δ / 27` within the
  transition zone, independent of the contact pressure.
- Added the argument `max_gap` to `ContactSurfacePair.kinematics()`, the maximum
  positive gap of a valid projection (default is 0.0, i.e. unchanged for
  `SolidBodyContact`). A Nitsche contact is also active for small positive gaps if the
  normal stress is compressive.
- Added `ContactSurfacePair.variations_projection()`, which returns the change of the
  natural element coordinates of the projected points and of the outward unit normal
  vectors. It is used by the friction and by the Nitsche contact.
- Added `felupe_contact._nitsche.SurfaceStress`, which evaluates the stress tensors of a
  solid body at the integration points of its contact surface and their change w.r.t.
  the displacements of the points of the cells of the faces, and the helpers
  `volume_cells()` (the cells of a mesh which contain the cells of a boundary region)
  and `select()`.
- Added the tests `tests/test_nitsche.py` (incl. the tangent of the force vector for
  all boundary regions with `SolidBody` and `SolidBodyNearlyIncompressible`, the patch
  test for one and for two materials with a stiffness ratio of 1000, the weights, a
  material model with state variables and a cutback) and Ex. 8, a rubber block which is
  pressed on a stiff base with two solid bodies.
- Added `felupe_contact.__version__`, like `felupe.__version__`.
- Added the workflow `publish-to-pypi.yml`, which builds the distributions on each push
  and publishes them on PyPI for each tag `v*` by trusted publishing (OIDC) instead of
  an API token, like FElupe. Before a release, it checks that the tag is the version of
  the package and the metadata of the distributions (`twine check --strict`), and it
  imports the wheel in a fresh environment.

### Fixed
- Fixed the connected bodies of a body with an enclosed cavity. The bodies were
  identified by the cells of the boundary regions, which are disconnected for a wall
  of more than two cells, i.e. the inner surface was detected as another body which
  penetrates the outer surface, even in the undeformed configuration. Now, the cells
  of the solid bodies are used if solid bodies are given.
- Fixed the contact search for self-contact if all faces on the outline of a mesh are
  used. The neighbours of a face occupied the candidates of the tree-query, i.e. some
  contact partners were not found. Now, the maximum number of neighbours is added to
  the number of candidates for self-contact.
- Fixed the package metadata: the project is named `felupe-contact` and its version is
  read from `felupe_contact.__about__`. Both were set to `felupe`, which made the build
  fail with `ModuleNotFoundError: No module named 'felupe'`.
- Fixed the option `:context:` of the `pyvista-plot` directive of the axisymmetric
  example in the docstring of `SolidBodyContact`, which takes no value (`close-figs` is
  a value of the `plot` directive of matplotlib). It raised an error in the build of the
  documentation.
- Fixed the `read-the-docs` dependency group: it now installs the documentation
  requirements and the optional dependencies of this package, `felupe-contact[all,docs]`.
  The group referenced `felupe[all,docs,examples]`, which was a self-reference to this
  package due to its wrong name. The examples of FElupe and their requirements (e.g.
  PyTorch from its own package index) are not required.
- Fixed the reference to `SolidBodyContact` in its docstring-example, which was given as
  `fem.SolidBodyContact`. The class is imported from `felupe_contact`.
- Fixed the *See Also*-reference of `SolidBodyContact`, which pointed to the
  non-existent `felupe.ContactRigidPlane`. It now refers to `felupe.MultiPointContact`
  and to `felupe.ContactRigidPlane` and `felupe.ContactRigidCylinder`, which are
  available since FElupe v11.0.0 and v11.2.0.
- Fixed the faces of the primary surface, which are assigned to the integration points
  of the secondary surface for the next evaluation (hysteresis of the contact search),
  if no integration point is in contact. They were kept from the evaluation before,
  i.e. after a complete loss of contact, an integration point got the face of an
  outdated evaluation. Now, no face is assigned, like for the integration points which
  are not in contact if other integration points are in contact.
- Fixed `SolidBodyContactNitsche` for time-dependent material models of FElupe v12.0.0
  and later, i.e. material models whose time increment is an input like the
  deformation gradient, e.g. `Hyperelastic(finite_strain_viscoelastic, mu=1.0,
  eta=1.0, nstatevars=6)`. The material model of a contact surface is evaluated with
  the time increment `time_step` of its solid body, e.g. updated by a `TimeStep` in the
  ramp of a step, and the cached stress tensors are re-evaluated for a new time
  increment. Before, `umat.gradient()` and `umat.hessian()` were called without the
  time increment, which raised a `ValueError`. Material models with a constant time
  increment, e.g. `dtime=1.0`, are unchanged. Tests are added for the force vector and
  the tangent, a missing time increment and a job with a time step item (skipped for
  FElupe before v12.0.0).
- Fixed the test of the state variables of a material model of `SolidBodyContactNitsche`
  for FElupe v12.0.0 and later. The state variables of `finite_strain_viscoelastic()`
  are now the deviation of the inelastic right Cauchy-Green deformation tensor from the
  identity, i.e. they stay zero for a rigid body motion. The test now distorts the
  upper block.

### Changed
- Changed `copy_statevars()`, which copies any dict of arrays or lists of arrays, e.g.
  the state variables of the material models of a Nitsche contact.
- Changed the assembly of `SolidBodyContact` into the helpers `_assemble_vector()`,
  `_assemble_matrix()` and `_diagonal()`, which are shared with
  `SolidBodyContactNitsche` (the results are unchanged).
- Changed the contact search of `ContactSurfacePair.kinematics()`, which is about ten
  times faster for contact surfaces with all faces on the outline of the meshes and
  about 60 times faster for many bodies (the results are unchanged):
  - The bounds of the faces of the primary surface (a sphere, the heights w.r.t. the
    tangent plane at the center, a bounding box and the maximum angle of the normal
    vectors) are evaluated on the extended range of the natural element coordinates of
    valid projections. Cheap and rigorous criteria discard the candidate face-pairs of
    the tree-query which are not able to touch before the expensive closest-point
    projection. These criteria are evaluated one after another on the remaining
    face-pairs.
  - Only the integration points within the bounding box of a body (enlarged by the
    maximum distance) are queried for the faces of this body, i.e. the effort doesn't
    grow quadratically with the number of bodies. The tree-query is limited by the
    maximum reach of the faces.
  - The face of the previous evaluation is always a candidate (hysteresis), even if it
    is not among the nearest faces of the tree-query.
  - The neighbours of the faces are only checked for self-contact. Without
    self-contact, they belong to the same body and are skipped by the tree-query.
- Changed `closest_point_projection()` to iterate only the pairs which are not
  converged yet (active set) and to evaluate the shape functions and their derivatives
  at once by `BatchedElement.evaluate()`.
- Changed the assembly of the contact stiffness matrix: the stiffness matrix of a
  face-pair is evaluated by a single contraction of the stacked variations of both
  faces instead of three blocks and the matrices of all surface pairs are summed up at
  once by the sparsity pattern of FElupe (`felupe.assembly._sparsity.SparsityPattern`).
  The sparsity pattern is re-used as long as the face-pairs in contact don't change.
  The force vector is summed up by `numpy.bincount()`. Both replace the conversion of
  all values from the COO- to the CSR-format and the addition of sparse matrices,
  which is about three times faster.
- Changed `connected_bodies()` to support a list of point-connectivities, e.g. of
  cells with different numbers of points.
- Changed Ex. 2 and Ex. 3 to create the contact on the solid bodies and the README to
  the solid-body mode of `SolidBodyContact`.
- Changed the assembly of the block of the contact stiffness matrix and of the part of
  the contact force vector, which contain only test- and trial-functions of the
  secondary surface, from an `IntegralForm` to the direct assembly which is already used
  for the coupling- and the primary-blocks. This unifies the treatment of both contact
  surfaces and it is required for axisymmetric fields: `IntegralForm` evaluates
  `fun[-1] / R` for an axisymmetric field, which is not defined on the rotation axis
  `R = 0`, and it raises an `UnboundLocalError` for a bilinear form with
  `grad_v=False` and `grad_u=False`. It is also faster, because an integral form
  assembles a dense sub-matrix for every cell of the boundary region while only a few
  integration points are in contact.
- Changed the argument `parallel` of `SolidBodyContact.assemble.vector()` and
  `SolidBodyContact.assemble.matrix()` to only activate the threaded tree-query of the
  broad-phase contact search. It activated the threaded assembly of the integral form of
  the secondary surface, which is no longer used.
- Changed `unit_normals()` to take the in-plane (tangent) vectors of the faces as a
  single array instead of two separate arrays. The normal vector of a face of a
  three-dimensional mesh is the cross product of its two in-plane vectors, the normal
  vector of a face (edge) of a two-dimensional mesh is its in-plane vector, rotated by
  minus 90 degrees.
- Changed `closest_point_projection()` to take the element formulation of the faces.
- Changed `ContactSurfacePair.kinematics()` to return also the deformed coordinates of
  the integration points in contact and the natural element coordinates of their
  projections, which are required by the friction.
- Changed `ContactSurfacePair.kinematics()` to return C-contiguous arrays, see the new
  helper `contiguous()`. The arrays of the face-pairs in contact are selected from the
  candidate face-pairs by advanced indexing of their last axis, which results in arrays
  that are not contiguous in memory. This slowed down the contractions by
  `numpy.einsum()` of the assembly by up to a factor of 50 for a single contraction. The
  assembly of the stiffness matrix of the frictionless contact is about 1.3 to 2 times
  faster, the one of the frictional contact about 1.2 to 1.6 times (the results are
  unchanged, bit for bit).
  The second derivatives of the surface coordinates are now evaluated by the hessian of
  the shape functions of the faces instead of the constant mixed second derivative of a
  bilinear quad, i.e. curved faces are supported.
- Changed the characteristic size of the faces of the contact surfaces to the
  `(dim - 1)`-th root of their mean differential volume. This is the edge length of a
  face of a three-dimensional mesh, as before, and the length of a face (edge) of a
  two-dimensional mesh.
- Changed the broad-phase contact search to query the faces of each body of the primary
  surface separately. Otherwise the faces of the own body of an integration point, which
  are always the closest ones, occupy the candidates of a query and hide the faces of
  the other bodies.
- Changed the array-layout of the contact kinematics to the array-layout of FElupe, i.e.
  the axes of the shape functions, of the components and of the natural element
  coordinates are the leading axes and the batch-axes are the trailing axes. This is the
  layout of the elements and of `felupe.math`, hence their functions are re-used instead
  of re-implemented. It also broadcasts the scalar-valued quantities of the face-pairs,
  like the gap, without a reshape and it evaluates about four times faster than the
  batched matrix products on a layout with leading batch-axes.
- Changed the minimum version of Python to 3.11, like FElupe (v12). The tests run on
  Python 3.11 and 3.14.
- Changed the tests of tox to run in parallel by `pytest-xdist`. The environment `core`
  runs the import-test with the required dependencies only, i.e. without the optional
  dependencies of FElupe.
- Changed the license-headers of the source files to SPDX license identifiers, like in
  FElupe. The headers stated that the files are part of FElupe.
- Changed the version to `0.1.0-dev`: the version of an unreleased development state is
  marked by the suffix `-dev`, like in FElupe. The first release on PyPI is `0.1.0`.
- Changed the required version of FElupe to v12.0.0 or later (`felupe>=12.0`). The
  new tox-environment `oldest` runs the tests with FElupe v12.0.0, for Python 3.11 in
  the workflow `upload-codecov.yml`.
- Changed the installation in the README and in the documentation to the package on
  PyPI, `pip install felupe-contact`. The development version is installed from the
  `main` branch. The link to the changelog in the README is absolute, because the README
  is also the description of the package on PyPI.
- Changed the development status of the package metadata from *Production/Stable* to
  *Alpha* and added `numpy` and `scipy` to the required dependencies, which are imported
  directly by this package.
- Changed the titles of Ex. 2 (all faces) and Ex. 3 (sub-meshes), which were equal to
  the title of Ex. 1, and moved all imports of the examples to their first cell.
- Changed the examples to print the contact object, which shows the estimated penalty
  stiffness, the smoothing and the number of integration points in contact. The text of
  the examples referred to the penalty stiffness, but only the number of integration
  points in contact was printed.

### Removed
- Removed the argument `order` of `BatchedElement.monomials()`. The partial
  derivatives of the shape functions are evaluated by the stacked coefficients of the
  derivatives instead of differentiating the monomials on each evaluation.
- Removed `ContactSurfacePair._assemble()` and `ContactSurfacePair._indices()` in favour
  of `ContactSurfacePair.dofs()` and the helpers `sparse_vector()` and
  `sparse_matrix()`.
- Removed `shape_function_quad()` and the hard-coded second derivative of the shape
  functions of a bilinear quad. Both are already available in `felupe.Quad`, which
  evaluates its shape functions, their gradients and their hessians for a batch of
  natural element coordinates.
- Removed the module-level constants `QUAD` and `D2HDRDS`, which hard-coded the faces of
  a boundary region as bilinear quads. The element formulation of the faces is now
  obtained from the cell type of the mesh of a boundary region.
- Removed `solve_2x2()` and `invert_2x2()` in favour of `felupe.math.det()`,
  `felupe.math.inv()` and `felupe.math.dot()`. A singular local equation system of the
  closest-point projection is still regularized, now by passing a regularized
  determinant to `felupe.math.inv()`.
- Removed the hand-written cross products, norms and dyadic products in favour of
  `felupe.math.cross()`, `felupe.math.norm()`, `felupe.math.dya()`,
  `felupe.math.transpose()` and `felupe.math.dot()`. The outward unit normal vectors of
  both contact surfaces are now evaluated by a single helper `unit_normals()`.
- Removed the hand-written interpolation of the deformed coordinates at the integration
  points of the secondary surface in favour of `felupe.Field.interpolate()`.
- Removed the configuration of isort in `pyproject.toml`, which is replaced by ruff.
