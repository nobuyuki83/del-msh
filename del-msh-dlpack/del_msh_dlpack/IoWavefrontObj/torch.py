import pathlib

import torch

from . import _load_arrays


def load(path_file: str | pathlib.Path):
    """Return the 12 fields of IoWavefrontObj.load with float32 and uint32 CPU tensors."""
    return _load_arrays(path_file, torch.from_dlpack)


def save_trimesh3(tri2vtx: torch.Tensor, vtx2xyz: torch.Tensor, path_file: str):
    """Save a triangle mesh to a Wavefront OBJ file.

    Args:
        tri2vtx: (num_tri, 3) uint32 - triangle connectivity (CPU only)
        vtx2xyz: (num_vtx, 3) float32 - vertex positions (CPU only)
        path_file: output file path
    """
    assert tri2vtx.device.type == "cpu"
    assert vtx2xyz.device.type == "cpu"

    from .. import IoWavefrontObj

    IoWavefrontObj.save_trimesh3(
        tri2vtx.__dlpack__(), vtx2xyz.detach().__dlpack__(), path_file
    )


def save_points(xyz: torch.Tensor, path: str):
    """
    Save a point cloud as a Wavefront OBJ file (vertices only, no faces).

    Args:
        xyz: (N, 3) float tensor of 3D point positions.
        path: Output file path.
    """
    xyz = xyz.detach().cpu().to(torch.float32).numpy()
    with open(path, "w", encoding="utf-8") as f:
        f.write("# OBJ point cloud\n")
        for x, y, z in xyz:
            f.write(f"v {x} {y} {z}\n")  # 頂点定義のみ
    print(f"Saved {len(xyz)} points to {path}")


def load_tri_mesh3(path: pathlib.Path):
    """Minimal OBJ loader that returns (tri2vtx, vtx2xyz) as torch tensors."""
    verts = []
    faces = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("v "):
                parts = line.split()
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif line.startswith("f "):
                parts = line.split()[1:]
                # Support "f v", "f v/vt", "f v/vt/vn", "f v//vn"
                indices = [int(p.split("/")[0]) - 1 for p in parts]
                # Triangulate fan (handles quads etc., though bunny should be all tris)
                for i in range(1, len(indices) - 1):
                    faces.append([indices[0], indices[i], indices[i + 1]])
    vtx2xyz = torch.tensor(verts, dtype=torch.float32)
    tri2vtx = torch.tensor(faces, dtype=torch.uint32)
    return tri2vtx, vtx2xyz
