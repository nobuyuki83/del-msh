import numpy as np

#
from .. import util_numpy


def update_pix2tri(
    tri2vtx: np.ndarray,
    vtx2xyz: np.ndarray,
    node2tri_btree: np.ndarray,
    node2aabb: np.ndarray,
    transform_ndc2world: np.ndarray,
    pix2tri: np.ndarray,
):
    num_tri = tri2vtx.shape[0]
    num_vtx = vtx2xyz.shape[0]
    num_node = node2tri_btree.shape[0]
    img_w = pix2tri.shape[1]
    img_h = pix2tri.shape[0]
    #
    print(num_node, num_tri, num_vtx)
    assert num_node == num_tri * 2 - 1
    util_numpy.assert_shape_dtype(tri2vtx, (num_tri, 3), np.uint32)
    util_numpy.assert_shape_dtype(vtx2xyz, (num_vtx, 3), np.float32)
    util_numpy.assert_shape_dtype(node2tri_btree, (num_node, 3), np.uint32)
    util_numpy.assert_shape_dtype(node2aabb, (num_node, 6), np.float32)
    util_numpy.assert_shape_dtype(pix2tri, (img_h, img_w), np.uint32)
    #
    from ..Pix2Tri import update_pix2tri

    update_pix2tri(
        tri2vtx.__dlpack__(),
        vtx2xyz.__dlpack__(),
        node2tri_btree.__dlpack__(),
        node2aabb.__dlpack__(),
        transform_ndc2world.T.copy().__dlpack__(),
        pix2tri.__dlpack__(),
    )
