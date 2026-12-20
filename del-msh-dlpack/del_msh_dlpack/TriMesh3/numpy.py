import numpy as np
from .. import util_numpy
from .. import _CapsuleAsDLPack


def make_tri2centroid(tri2vtx: np.ndarray, vtx2xyz: np.ndarray) -> np.ndarray:
    """compute centroids of triangles

    Args:
        tri2vtx: (num_tri, 3) uint32
        vtx2xyz: (num_vtx, 3) float32
    Returns:
        tri2centroid: (num_tri, 3) float32
    """
    assert tri2vtx.shape[1] == 3 and tri2vtx.dtype == np.uint32
    assert vtx2xyz.shape[1] == 3 and vtx2xyz.dtype == np.float32
    idx = tri2vtx.astype(np.int64)
    return (vtx2xyz[idx[:, 0]] + vtx2xyz[idx[:, 1]] + vtx2xyz[idx[:, 2]]) / 3.0


def tri2normal(tri2vtx: np.ndarray, vtx2xyz: np.ndarray):
    num_tri = tri2vtx.shape[0]
    num_vtx = vtx2xyz.shape[0]
    #
    util_numpy.assert_shape_dtype(tri2vtx, (num_tri, 3), np.uint32)
    util_numpy.assert_shape_dtype(vtx2xyz, (num_vtx, 3), np.float32)
    #
    tri2nrm = np.zeros(shape=(num_tri, 3), dtype=np.float32)
    #
    from .. import TriMesh3

    TriMesh3.tri2normal(
        tri2vtx.__dlpack__(), vtx2xyz.__dlpack__(), tri2nrm.__dlpack__()
    )
    return tri2nrm


def bwd_tri2normal(tri2vtx: np.ndarray, vtx2xyz: np.ndarray, dw_tri2nrm: np.ndarray):
    num_tri = tri2vtx.shape[0]
    num_vtx = vtx2xyz.shape[0]
    #
    assert tri2vtx.shape == (num_tri, 3) and tri2vtx.dtype == np.uint32
    assert vtx2xyz.shape == (num_vtx, 3) and vtx2xyz.dtype == np.float32
    assert len(dw_tri2nrm.shape) == 2
    assert dw_tri2nrm.shape[1] == 3
    assert dw_tri2nrm.dtype == np.float32
    #
    dw_vtx2xyz = np.ndarray(shape=(num_vtx, 3), dtype=np.float32)
    #
    from .. import TriMesh3

    TriMesh3.bwd_tri2normal(
        tri2vtx.__dlpack__(),
        vtx2xyz.__dlpack__(),
        dw_tri2nrm.__dlpack__(),
        dw_vtx2xyz.__dlpack__(),
    )
    return dw_vtx2xyz


def make_bvhnodes_bvhnode2aabb(tri2vtx: np.ndarray, vtx2xyz: np.ndarray):
    num_vtx = vtx2xyz.shape[0]
    num_tri = tri2vtx.shape[0]
    util_numpy.assert_shape_dtype(tri2vtx, (num_tri, 3), np.uint32)
    util_numpy.assert_shape_dtype(vtx2xyz, (num_vtx, 3), np.float32)
    #
    tri2cog = make_tri2centroid(tri2vtx, vtx2xyz)
    from ..Vtx2Xyz.numpy import normalize_to_unit_cube

    transform_co2unit = normalize_to_unit_cube(vtx2xyz)
    #
    from ..Mortons.numpy import vtx2morton_from_vtx2co

    tri2morton = vtx2morton_from_vtx2co(tri2cog, transform_co2unit)
    idx2tri = np.argsort(tri2morton)
    idx2morton = tri2morton[idx2tri]
    idx2tri = idx2tri.astype(np.uint32)
    from ..Mortons.numpy import make_bvhnodes_from_sorted_mortons

    node2tri_btree = make_bvhnodes_from_sorted_mortons(idx2tri, idx2morton)
    num_node = node2tri_btree.shape[0]
    #
    node2aabb = np.ndarray(shape=(num_node, 6), dtype=np.float32)
    vtx2xyz1 = np.zeros(shape=(0, 3), dtype=np.float32)
    from .. import TriMesh3

    TriMesh3.make_bvhnode2aabb_from_bvhnodes(
        tri2vtx.__dlpack__(),
        vtx2xyz.__dlpack__(),
        vtx2xyz1.__dlpack__(),
        node2tri_btree.__dlpack__(),
        node2aabb.__dlpack__(),
    )
    return node2tri_btree, node2aabb


def cotangent_laplacian(tri2vtx: np.ndarray, vtx2xyz: np.ndarray):
    """Cotangent Laplacian of a triangle mesh as a sparse matrix in CRS form.

    Off-diagonal entries are -(cot a + cot b) / 2 for each edge, where a and b are
    the angles opposite the edge. The diagonal is minus the row sum, so each row sums to zero.

    Args:
        tri2vtx: (num_tri, 3) uint32 - triangle connectivity
        vtx2xyz: (num_vtx, 3) float32 - vertex positions
    Returns:
        row2idx: (num_vtx + 1,) uint32 - offsets into idx2col / idx2val for each row
        idx2col: (num_idx,) uint32 - column (vertex) of each off-diagonal entry
        idx2val: (num_idx,) float32 - off-diagonal values
        row2val: (num_vtx,) float32 - diagonal values
    """
    assert tri2vtx.dtype == np.uint32 and tri2vtx.ndim == 2 and tri2vtx.shape[1] == 3
    assert vtx2xyz.dtype == np.float32 and vtx2xyz.ndim == 2 and vtx2xyz.shape[1] == 3

    from .. import _CapsuleAsDLPack
    from .. import TriMesh3

    caps = TriMesh3.cotangent_laplacian(
        np.ascontiguousarray(tri2vtx).__dlpack__(),
        np.ascontiguousarray(vtx2xyz).__dlpack__(),
    )
    row2idx, idx2col, idx2val, row2val = (
        np.from_dlpack(_CapsuleAsDLPack(cap)).copy() for cap in caps
    )
    return row2idx, idx2col, idx2val, row2val


def capsule(
    radius: float = 1.0,
    length: float = 1.0,
    ndiv_circumference: int = 32,
    ndiv_longtitude: int = 32,
    ndiv_length: int = 32,
):
    """Generate a capsule along the y axis, centered at the origin.

    Args:
        radius: radius of the cylinder and of the hemispherical caps
        length: length of the cylindrical part
        ndiv_circumference: number of divisions around the y axis (>= 3)
        ndiv_longtitude: number of divisions of each cap from its pole to the cylinder (>= 1)
        ndiv_length: number of divisions along the cylindrical part (>= 1)
    Returns:
        tri2vtx: (num_tri, 3) uint32 - triangle connectivity
        vtx2xyz: (num_vtx, 3) float32 - vertex positions
    """
    from .. import TriMesh3

    caps = TriMesh3.capsule(
        radius, length, ndiv_circumference, ndiv_longtitude, ndiv_length
    )
    return tuple(np.from_dlpack(_CapsuleAsDLPack(c)).copy() for c in caps)


def cylinder(
    radius: float = 1.0,
    length: float = 1.0,
    ndiv_circumference: int = 32,
    ndiv_length: int = 8,
    is_closed_end: bool = True,
    is_center: bool = True,
):
    """Generate a cylinder along the y axis.

    Args:
        radius: radius of the cylinder
        length: length of the cylinder
        ndiv_circumference: number of divisions around the y axis (>= 3)
        ndiv_length: number of divisions along the y axis (>= 1)
        is_closed_end: if True, both ends are capped
        is_center: if True, centered at the origin; otherwise it spans 0 <= y <= length
    Returns:
        tri2vtx: (num_tri, 3) uint32 - triangle connectivity
        vtx2xyz: (num_vtx, 3) float32 - vertex positions
    """
    from .. import TriMesh3

    caps = TriMesh3.cylinder(
        radius, length, ndiv_circumference, ndiv_length, is_closed_end, is_center
    )
    return tuple(np.from_dlpack(_CapsuleAsDLPack(c)).copy() for c in caps)


def hemisphere(
    radius: float = 1.0, ndiv_longtitude: int = 32, ndiv_latitude: int = 32
):
    """Generate the upper hemisphere (z >= 0) centered at the origin, without the bottom disk.

    Args:
        radius: radius of the hemisphere
        ndiv_longtitude: number of divisions from the pole to the equator (>= 1)
        ndiv_latitude: number of divisions around the z axis (>= 3)
    Returns:
        tri2vtx: (num_tri, 3) uint32 - triangle connectivity
        vtx2xyz: (num_vtx, 3) float32 - vertex positions
    """
    from .. import TriMesh3

    caps = TriMesh3.hemisphere(radius, ndiv_longtitude, ndiv_latitude)
    return tuple(np.from_dlpack(_CapsuleAsDLPack(c)).copy() for c in caps)


def extend_avoid_intersection(
    tri2vtx: np.ndarray, vtx2xyz: np.ndarray, step: float, num_iter: int
) -> np.ndarray:
    """Move every vertex away from the mesh.

    Each vertex first moves by `step` along its normal, then `num_iter - 1` more steps
    away from the triangles, so the moved vertices do not cross the mesh. The mesh
    itself is not changed. The computation is done in float64.

    Args:
        tri2vtx: (num_tri, 3) uint32 - triangle connectivity
        vtx2xyz: (num_vtx, 3) float32 or float64 - vertex positions
        step: length of each step
        num_iter: number of steps (>= 1)
    Returns:
        vtx2xyz: (num_vtx, 3) - moved vertex positions, same dtype as the input
    """
    assert tri2vtx.dtype == np.uint32 and tri2vtx.ndim == 2 and tri2vtx.shape[1] == 3
    assert vtx2xyz.dtype in (np.float32, np.float64)
    assert vtx2xyz.ndim == 2 and vtx2xyz.shape[1] == 3
    from .. import TriMesh3

    cap = TriMesh3.extend_avoid_intersection(
        np.ascontiguousarray(tri2vtx).__dlpack__(),
        np.ascontiguousarray(vtx2xyz).__dlpack__(),
        step,
        num_iter,
    )
    return np.from_dlpack(_CapsuleAsDLPack(cap)).copy()
