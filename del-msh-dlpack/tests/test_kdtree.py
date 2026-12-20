import numpy as np
import pytest
import torch

from del_msh_dlpack.KdTree import numpy as kd_np
from del_msh_dlpack.KdTree import torch as kd_torch


def test_topology_and_edges():
    xy = np.array([[0, 3], [1, 0], [3, 2], [5, 6], [2, 2]], dtype=np.float64)
    missing = np.iinfo(np.uintp).max
    tree = kd_np.build_topology(xy)
    assert tree.dtype == np.uintp
    np.testing.assert_array_equal(
        tree,
        np.array(
            [
                [4, 1, 3],
                [0, 2, missing],
                [1, missing, missing],
                [3, 4, missing],
                [2, missing, missing],
            ],
            dtype=np.uintp,
        ),
    )
    edges = kd_np.build_edge(tree, xy)
    assert edges.dtype == np.float64
    np.testing.assert_array_equal(
        edges,
        [
            [[2, 0], [2, 6]],
            [[0, 3], [2, 3]],
            [[1, 0], [1, 3]],
            [[2, 6], [5, 6]],
            [[3, 0], [3, 6]],
            [[0, 0], [5, 0]],
            [[5, 0], [5, 6]],
            [[5, 6], [0, 6]],
            [[0, 6], [0, 0]],
        ],
    )


def test_torch_matches_numpy():
    xy = np.random.default_rng(42).random((2, 100)).T
    points = torch.from_numpy(xy)
    tree = kd_np.build_topology(xy)
    nodes = kd_torch.build_topology(points)
    np.testing.assert_array_equal(nodes.numpy(), tree)
    for bounds in [(), ([-1, -2], [3, 4])]:
        edges = kd_np.build_edge(tree, xy, *bounds)
        segments = kd_torch.build_edge(nodes, points, *bounds)
        torch.testing.assert_close(segments, torch.from_numpy(edges), rtol=0, atol=0)


def test_explicit_bounds():
    xy = np.array([[1.0, 2.0]])
    tree = kd_np.build_topology(xy)
    edges = kd_np.build_edge(tree, xy, vmin=[-1, -2], vmax=[3, 4])
    np.testing.assert_array_equal(edges[0], [[1, -2], [1, 4]])
    np.testing.assert_array_equal(edges[-1], [[-1, 4], [-1, -2]])


def test_invalid_inputs():
    with pytest.raises(ValueError):
        kd_np.build_topology(np.zeros((3, 3)))
    with pytest.raises(ValueError):
        kd_np.build_topology(np.array([[0, np.nan]]))
    xy = np.array([[1.0, 2.0], [3.0, 4.0]])
    tree = kd_np.build_topology(xy)
    tree[0, 1] = 0
    with pytest.raises(ValueError):
        kd_np.build_edge(tree, xy)
