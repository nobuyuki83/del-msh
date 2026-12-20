"""CPU operations on two-dimensional KD-trees using DLPack capsules."""


def build_topology(vtx2xy):
    from ..del_msh_dlpack import kdtree_build_2d

    return kdtree_build_2d(vtx2xy)


def build_edge(tree, vtx2xy, vmin=None, vmax=None):
    from ..del_msh_dlpack import kdtree_edge_2d

    return kdtree_edge_2d(tree, vtx2xy, vmin, vmax)
