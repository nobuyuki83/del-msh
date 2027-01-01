//! method for VTK files

/// "#[repr(u32)]" is for "as" operator: t = VtkElementType::TETRA as u32 // t == 5
#[repr(u32)]
pub enum VtkElementType {
    TRIANGLE = 5,
    QUAD = 9,
    TETRA = 10,
    HEXAHEDRON = 12,
    WEDGE = 13,
    PYRAMID = 14,
}

pub fn write_vtk_points<T>(
    file: &mut std::fs::File,
    name: &str,
    vtx2xyz: &[[T; 3]],
) -> std::io::Result<()>
where
    T: std::fmt::Display,
{
    use std::io::Write;
    let np = vtx2xyz.len();
    writeln!(file, "# vtk DataFile Version 2.0")?;
    writeln!(file, "{name}")?;
    writeln!(file, "ASCII")?;
    writeln!(file, "DATASET UNSTRUCTURED_GRID")?;
    writeln!(file, "POINTS {np} float")?;
    for xyz in vtx2xyz.iter() {
        writeln!(file, "{} {} {}", xyz[0], xyz[1], xyz[2])?;
    }
    Ok(())
}

pub fn write_vtk_cells(
    file: &mut std::fs::File,
    vtk_elem_type: VtkElementType,
    elem2vtx: &[usize],
) -> std::io::Result<()> {
    let num_node = match vtk_elem_type {
        VtkElementType::TRIANGLE => 3,
        VtkElementType::QUAD => 4,
        VtkElementType::TETRA => 4,
        VtkElementType::HEXAHEDRON => 8,
        VtkElementType::PYRAMID => 5,
        VtkElementType::WEDGE => 6,
    };
    let num_elem = elem2vtx.len() / num_node;
    assert_eq!(elem2vtx.len(), num_elem * num_node);
    use std::io::Write;
    let mut writer = std::io::BufWriter::new(file);
    writeln!(writer, "CELLS {} {}", num_elem, num_elem * (num_node + 1))?;
    for av in elem2vtx.chunks(num_node) {
        write!(writer, "{num_node}")?;
        for v in av {
            write!(writer, " {v}")?;
        }
        writeln!(writer)?;
    }
    writeln!(writer, "CELL_TYPES {num_elem}")?;
    {
        let id_elem = vtk_elem_type as usize;
        for _ in 0..num_elem {
            writeln!(writer, "{id_elem}")?;
        }
    }
    writer.flush()?;
    Ok(())
}

pub fn write_vtk_cells_mix<IDX>(
    file: &mut std::fs::File,
    tet2vtx: &[[IDX; 4]],
    pyramid2vtx: &[[IDX; 5]],
    prism2vtx: &[[IDX; 6]],
    hex2vtx: &[[IDX; 8]],
) -> std::io::Result<()>
where
    IDX: num_traits::PrimInt + std::fmt::Display,
{
    let num_tet = tet2vtx.len();
    let num_pyramid = pyramid2vtx.len();
    let num_prism = prism2vtx.len();
    let num_hex = hex2vtx.len();
    let num_elem = num_tet + num_pyramid + num_prism + num_hex;
    let num_idx = 5 * num_tet + 6 * num_pyramid + 7 * num_prism + 9 * num_hex;
    use std::io::Write;
    let mut writer = std::io::BufWriter::new(file);
    writeln!(writer, "CELLS {num_elem} {num_idx}")?;
    for av in tet2vtx.iter() {
        write!(writer, "4")?;
        av.iter().for_each(|v| write!(writer, " {v}").unwrap());
        writeln!(writer)?;
    }
    for av in pyramid2vtx.iter() {
        write!(writer, "5")?;
        av.iter().for_each(|v| write!(writer, " {v}").unwrap());
        writeln!(writer)?;
    }
    for av in prism2vtx.iter() {
        write!(writer, "6")?;
        //av.iter().for_each(|v| write!(writer, " {v}").unwrap());
        writeln!(
            writer,
            " {} {} {} {} {} {}",
            av[0], av[2], av[1], av[3], av[5], av[4]
        )
        .unwrap();
    }
    for av in hex2vtx.iter() {
        write!(writer, "8")?;
        //av.iter().for_each(|v| write!(writer, " {v}").unwrap());
        writeln!(
            writer,
            " {} {} {} {} {} {} {} {}",
            av[0], av[1], av[2], av[3], av[4], av[5], av[6], av[7]
        )
        .unwrap();
    }
    writeln!(writer, "CELL_TYPES {num_elem}")?;
    for _ in 0..num_tet {
        writeln!(writer, "{}", VtkElementType::TETRA as u32).unwrap();
    }
    for _ in 0..num_pyramid {
        writeln!(writer, "{}", VtkElementType::PYRAMID as u32).unwrap();
    }
    for _ in 0..num_prism {
        writeln!(writer, "{}", VtkElementType::WEDGE as u32).unwrap();
    }
    for _ in 0..num_hex {
        writeln!(writer, "{}", VtkElementType::HEXAHEDRON as u32).unwrap();
    }
    writer.flush()?;
    Ok(())
}

/// Write mixed polyhedron mesh cells from a CSR (jagged) array.
/// Element type is inferred from node count: 4→tet, 5→pyramid, 6→prism, 8→hex.
pub fn write_vtk_cells_polyhedron<IDX>(
    file: &mut std::fs::File,
    elem2idx_offset: &[IDX],
    idx2vtx: &[IDX],
) -> std::io::Result<()>
where
    IDX: num_traits::PrimInt + std::fmt::Display,
{
    use std::io::Write;
    let num_elem = elem2idx_offset.len() - 1;
    let num_idx: usize = elem2idx_offset
        .iter()
        .enumerate()
        .skip(1)
        .map(|(i, &e)| {
            let num_node = (e - elem2idx_offset[i - 1]).to_usize().unwrap();
            num_node + 1
        })
        .sum();
    let mut writer = std::io::BufWriter::new(file);
    writeln!(writer, "CELLS {num_elem} {num_idx}")?;
    for i_elem in 0..num_elem {
        let i0 = elem2idx_offset[i_elem].to_usize().unwrap();
        let i1 = elem2idx_offset[i_elem + 1].to_usize().unwrap();
        let av = &idx2vtx[i0..i1];
        match av.len() {
            4 => writeln!(writer, "4 {} {} {} {}", av[0], av[1], av[2], av[3])?,
            5 => writeln!(
                writer,
                "5 {} {} {} {} {}",
                av[0], av[1], av[2], av[3], av[4]
            )?,
            6 => writeln!(
                writer,
                "6 {} {} {} {} {} {}",
                av[0], av[2], av[1], av[3], av[5], av[4]
            )?,
            8 => writeln!(
                writer,
                "8 {} {} {} {} {} {} {} {}",
                av[0], av[1], av[2], av[3], av[4], av[5], av[6], av[7]
            )?,
            n => panic!("unsupported element with {n} nodes"),
        }
    }
    writeln!(writer, "CELL_TYPES {num_elem}")?;
    for i_elem in 0..num_elem {
        let num_node = (elem2idx_offset[i_elem + 1] - elem2idx_offset[i_elem])
            .to_usize()
            .unwrap();
        let cell_type = match num_node {
            4 => VtkElementType::TETRA as u32,
            5 => VtkElementType::PYRAMID as u32,
            6 => VtkElementType::WEDGE as u32,
            8 => VtkElementType::HEXAHEDRON as u32,
            n => panic!("unsupported element with {n} nodes"),
        };
        writeln!(writer, "{cell_type}")?;
    }
    writer.flush()?;
    Ok(())
}

pub fn write_vtk_data_point_scalar<T>(
    file: &mut std::fs::File,
    vtx2data: &[T],
    num_vtx: usize,
    num_stride: usize,
) -> std::io::Result<()>
where
    T: std::fmt::Display,
{
    use std::io::Write;
    writeln!(file, "SCALARS pointvalue float 1")?;
    writeln!(file, "LOOKUP_TABLE default")?;
    for ip in 0..num_vtx {
        writeln!(file, "{}", vtx2data[ip * num_stride])?;
    }
    Ok(())
}

pub fn write_vtk_points_with_velocity(
    file: &mut std::fs::File,
    points: &[[f32; 3]],
    velocities: &[[f32; 3]],
) -> std::io::Result<()> {
    assert_eq!(points.len(), velocities.len());

    let n = points.len();

    use std::io::Write;
    let mut w = std::io::BufWriter::new(file);

    writeln!(w, "# vtk DataFile Version 3.0")?;
    writeln!(w, "points with velocity")?;
    writeln!(w, "ASCII")?;
    writeln!(w, "DATASET POLYDATA")?;

    writeln!(w, "POINTS {} double", n)?;
    for p in points.iter() {
        writeln!(w, "{} {} {}", p[0], p[1], p[2])?;
    }

    writeln!(w, "VERTICES {} {}", n, 2 * n)?;
    for i in 0..n {
        writeln!(w, "1 {}", i)?;
    }

    writeln!(w, "POINT_DATA {}", n)?;
    writeln!(w, "VECTORS velocity double")?;
    for v in velocities.iter() {
        writeln!(w, "{} {} {}", v[0], v[1], v[2])?;
    }

    Ok(())
}

pub fn load_tet_mesh(path: &std::path::Path) -> (Vec<[usize; 4]>, Vec<[f32; 3]>) {
    use std::io::BufRead;
    let file = std::fs::File::open(path).expect("file not found.");
    let reader = std::io::BufReader::new(file);
    let mut lines = reader.lines().map(|l| l.unwrap());

    // skip header lines until "POINTS"
    let mut vtx2xyz = Vec::<[f32; 3]>::new();
    let mut cells_raw: Vec<Vec<usize>> = Vec::new();
    let mut cell_types: Vec<u32> = Vec::new();

    while let Some(line) = lines.next() {
        let line = line.trim().to_string();
        if line.starts_with("POINTS") {
            let num_pts: usize = line.split_whitespace().nth(1).unwrap().parse().unwrap();
            for _ in 0..num_pts {
                let l = lines.next().unwrap();
                let mut it = l.split_whitespace();
                let x: f32 = it.next().unwrap().parse().unwrap();
                let y: f32 = it.next().unwrap().parse().unwrap();
                let z: f32 = it.next().unwrap().parse().unwrap();
                vtx2xyz.push([x, y, z]);
            }
        } else if line.starts_with("CELLS") {
            let num_cells: usize = line.split_whitespace().nth(1).unwrap().parse().unwrap();
            for _ in 0..num_cells {
                let l = lines.next().unwrap();
                let mut it = l.split_whitespace();
                let n: usize = it.next().unwrap().parse().unwrap();
                let nodes: Vec<usize> = it.take(n).map(|v| v.parse().unwrap()).collect();
                cells_raw.push(nodes);
            }
        } else if line.starts_with("CELL_TYPES") {
            let num_cells: usize = line.split_whitespace().nth(1).unwrap().parse().unwrap();
            for _ in 0..num_cells {
                let l = lines.next().unwrap();
                let t: u32 = l.trim().parse().unwrap();
                cell_types.push(t);
            }
        }
    }

    let tet_type = VtkElementType::TETRA as u32;
    let tet2vtx: Vec<[usize; 4]> = cells_raw
        .iter()
        .zip(cell_types.iter())
        .filter(|(_, &t)| t == tet_type)
        .map(|(nodes, _)| [nodes[0], nodes[1], nodes[2], nodes[3]])
        .collect();

    (tet2vtx, vtx2xyz)
}

#[cfg(test)]
mod test {
    use crate::io::vtk::VtkElementType;

    #[test]
    fn trimesh3_scalardata() {
        let (tri2vtx, vtx2xyz) = crate::trimesh3_primitive::hemisphere_zup::<f64>(1., 16, 32);
        let path = std::path::Path::new("../target/out_del_msh_cpu/vtk__trimesh3_scalardata.vtk");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let mut file = std::fs::File::create(path).expect("file not found.");
        crate::io::vtk::write_vtk_points(&mut file, "hoge", &vtx2xyz).unwrap();
        crate::io::vtk::write_vtk_cells(
            &mut file,
            VtkElementType::TRIANGLE,
            tri2vtx.as_flattened(),
        )
        .unwrap();
        let vtx2data = {
            let mut vtx2data = Vec::<f64>::with_capacity(vtx2xyz.len());
            for xyz in vtx2xyz.iter() {
                let z = xyz[2];
                vtx2data.push(z.powi(3));
            }
            vtx2data
        };
        use std::io::Write;
        let _ = writeln!(file, "POINT_DATA {}", vtx2xyz.len());
        let _ = crate::io::vtk::write_vtk_data_point_scalar(&mut file, &vtx2data, vtx2xyz.len(), 1);
    }
}
