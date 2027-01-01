//! methods for OFF files

use anyhow::Context;

#[allow(clippy::identity_op)]
pub fn save_tri_mesh<P: AsRef<std::path::Path>, T>(
    filepath: P,
    tri2vtx: &[[usize; 3]],
    vtx2xyz: &[[T; 3]],
) where
    T: std::fmt::Display,
{
    let mut file = std::fs::File::create(filepath).expect("file not found.");
    use std::io::Write;
    let num_tri = tri2vtx.len();
    let num_vtx = vtx2xyz.len();
    writeln!(file, "OFF {num_vtx} {num_tri} 0").expect("fail");
    for p in vtx2xyz.iter() {
        writeln!(file, "{} {} {}", p[0], p[1], p[2]).expect("fail");
    }
    for t in tri2vtx.iter() {
        writeln!(file, "3 {} {} {}", t[0], t[1], t[2]).expect("fail");
    }
}

/// Read the next line that has data, skipping blank lines and `#` comments.
fn next_data_line(reader: &mut impl std::io::BufRead) -> anyhow::Result<String> {
    let mut line = String::new();
    loop {
        line.clear();
        anyhow::ensure!(
            reader.read_line(&mut line)? != 0,
            "unexpected end of OFF file"
        );
        let data = line.split('#').next().unwrap_or("").trim();
        if !data.is_empty() {
            return Ok(data.to_string());
        }
    }
}

/// load OFF file and output triangle mesh
///
/// The element counts can be either on the line after `OFF` or on the same line.
/// Blank lines and `#` comments are skipped.
/// * `file_path` - path to the file
#[allow(clippy::type_complexity)]
pub fn load_as_tri_mesh<P: AsRef<std::path::Path>, Index, Real>(
    file_path: P,
) -> anyhow::Result<(Vec<[Index; 3]>, Vec<[Real; 3]>)>
where
    Real: std::str::FromStr,
    <Real as std::str::FromStr>::Err: std::fmt::Debug,
    Index: num_traits::PrimInt + 'static,
    usize: num_traits::AsPrimitive<Index>,
{
    let file = std::fs::File::open(file_path)?;
    let mut reader = std::io::BufReader::new(file);
    let header = next_data_line(&mut reader)?;
    let counts = header
        .strip_prefix("OFF")
        .filter(|s| s.is_empty() || s.starts_with(char::is_whitespace))
        .with_context(|| format!("not an OFF file: the first line is \"{header}\""))?;
    let counts = if counts.is_empty() {
        next_data_line(&mut reader)?
    } else {
        counts.to_string()
    };
    let strs: Vec<_> = counts.split_whitespace().collect();
    anyhow::ensure!(
        strs.len() >= 2,
        "OFF file needs the numbers of vertices and faces, but got \"{counts}\""
    );
    use std::str::FromStr;
    let num_vtx = usize::from_str(strs[0])?;
    let num_elem = usize::from_str(strs[1])?;
    // dbg!(num_vtx, num_elem);
    let mut vtx2xyz = Vec::<[Real; 3]>::with_capacity(num_vtx);
    for _i_vtx in 0..num_vtx {
        let line = next_data_line(&mut reader)?;
        let strs: Vec<_> = line.split_whitespace().collect();
        assert_eq!(strs.len(), 3);
        let x = Real::from_str(strs[0]).unwrap();
        let y = Real::from_str(strs[1]).unwrap();
        let z = Real::from_str(strs[2]).unwrap();
        vtx2xyz.push([x, y, z]);
    }
    let mut elem2vtx = Vec::<[Index; 3]>::with_capacity(num_elem);
    for _i_elem in 0..num_elem {
        let line = next_data_line(&mut reader)?;
        let strs: Vec<_> = line.split_whitespace().collect();
        assert_eq!(strs.len(), 4);
        assert_eq!(strs[0], "3");
        let i0 = usize::from_str(strs[1]).unwrap();
        let i1 = usize::from_str(strs[2]).unwrap();
        let i2 = usize::from_str(strs[3]).unwrap();
        use num_traits::AsPrimitive;
        elem2vtx.push([i0.as_(), i1.as_(), i2.as_()]);
    }
    Ok((elem2vtx, vtx2xyz))
}

#[cfg(test)]
mod tests {
    type Mesh = (Vec<[usize; 3]>, Vec<[f32; 3]>);

    fn load(name: &str, content: &str) -> anyhow::Result<Mesh> {
        let path =
            std::env::temp_dir().join(format!("del_msh_off_{name}_{}.off", std::process::id()));
        std::fs::write(&path, content)?;
        let result = super::load_as_tri_mesh(&path);
        std::fs::remove_file(&path)?;
        result
    }

    #[test]
    fn load_header_variants() -> anyhow::Result<()> {
        let body = "0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n";
        let expected: Mesh = (
            vec![[0, 1, 2]],
            vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
        );
        for (name, header) in [
            ("one_line", "OFF 3 1 0\n"),
            ("two_lines", "OFF\n3 1 0\n"),
            ("crlf", "OFF\r\n3 1 0\r\n"),
            ("comment", "# mesh\nOFF # header\n\n# counts\n3 1 0\n\n"),
        ] {
            assert_eq!(load(name, &format!("{header}{body}"))?, expected, "{name}");
        }
        Ok(())
    }

    #[test]
    fn load_invalid_header_is_error() {
        for (name, content) in [
            ("empty", ""),
            ("no_counts", "OFF\n"),
            ("few_counts", "OFF\n3\n"),
            ("other_format", "COFF\n3 1 0\n"),
            ("truncated", "OFF\n3 1 0\n0 0 0\n"),
        ] {
            assert!(load(name, content).is_err(), "{name}");
        }
    }

    #[test]
    fn save_and_load() -> anyhow::Result<()> {
        let tri2vtx = vec![[0, 1, 2]];
        let vtx2xyz = vec![[0f32, 0., 0.], [1., 0., 0.], [0., 1.5, 0.]];
        let path =
            std::env::temp_dir().join(format!("del_msh_off_save_{}.off", std::process::id()));
        super::save_tri_mesh(&path, &tri2vtx, &vtx2xyz);
        let result = super::load_as_tri_mesh::<_, usize, f32>(&path);
        std::fs::remove_file(&path)?;
        assert_eq!(result?, (tri2vtx, vtx2xyz));
        Ok(())
    }
}
