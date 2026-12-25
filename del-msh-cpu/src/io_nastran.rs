//! reading Nastran file
use num_traits::AsPrimitive;

/// Parse a real number of Nastran.
///
/// The exponent may be written with `E` or `D` (`1.5E-2`, `1.5D-2`),
/// or only with its sign (`1.5-2`). All of these mean `0.015`.
fn parse(s: &str) -> f32 {
    let mut number = s.trim().to_ascii_lowercase().replace('d', "e");
    if !number.contains('e') {
        // a sign that is not at the beginning starts the exponent
        if let Some(i) = number.rfind(['+', '-']).filter(|&i| i != 0) {
            number.insert(i, 'e');
        }
    }
    number
        .parse::<f32>()
        .unwrap_or_else(|e| panic!("invalid real number in Nastran file: \"{s}\" ({e})"))
}

#[test]
fn test_parse() {
    for (s, expected) in [
        ("1.5", 1.5),
        ("-1.5", -1.5),
        ("+1.5", 1.5),
        (" 7. ", 7.),
        ("-.5", -0.5),
        ("1.5-2", 0.015),
        ("1.5+2", 150.),
        ("-1.5-2", -0.015),
        ("-1.5+2", -150.),
        ("+1.5+2", 150.),
        ("1.5E-2", 0.015),
        ("-1.5e+2", -150.),
        ("1.5E2", 150.),
        ("1.5D-2", 0.015),
    ] {
        assert_eq!(parse(s), expected, "{s}");
    }
}

#[test]
fn test_load_tri_mesh() -> anyhow::Result<()> {
    let grid = |id: usize, x: &str, y: &str, z: &str| {
        format!("{:<8}{id:>8}{:>8}{x:>8}{y:>8}{z:>8}\n", "GRID", "")
    };
    let content = [
        grid(10, "-1.5+2", "0.0", "0.0"),
        grid(20, "1.5E-2", "1.0", "0.0"),
        grid(30, "0.0", "2.5-1", "-1.0"),
        format!(
            "{:<8}{:>8}{:>8}{:>8}{:>8}{:>8}\n",
            "CTRIA3", 1, 1, 10, 20, 30
        ),
    ]
    .concat();
    let path = std::env::temp_dir().join(format!("del_msh_nastran_{}.nas", std::process::id()));
    std::fs::write(&path, content)?;
    let (tri2vtx, vtx2xyz) = load_tri_mesh::<_, usize>(&path);
    std::fs::remove_file(&path)?;
    assert_eq!(tri2vtx, [[0, 1, 2]]);
    assert_eq!(vtx2xyz, [[-150., 0., 0.], [0.015, 1., 0.], [0., 0.25, -1.]]);
    Ok(())
}

pub fn load_tri_mesh<P, Index>(path: P) -> (Vec<[Index; 3]>, Vec<[f32; 3]>)
where
    P: AsRef<std::path::Path>,
    Index: num_traits::PrimInt + std::str::FromStr + 'static + AsPrimitive<usize>,
    <Index as std::str::FromStr>::Err: std::fmt::Debug,
    usize: AsPrimitive<Index>,
{
    let mut vtx2xyz = vec![];
    let mut vtx2idx: Vec<Index> = vec![];
    let mut tri2idx: Vec<Index> = vec![];
    //
    let file = std::fs::File::open(path).expect("file not found.");
    let reader = std::io::BufReader::new(file);
    use std::io::BufRead;
    for line in reader.lines().map_while(Result::ok) {
        // println!("{:?}", line);
        if line.starts_with("GRID") {
            assert_eq!(line.len(), 48);
            let _ = line.get(0..9);
            let idx = line.get(9..24);
            let idx = idx.unwrap().trim().parse::<Index>().unwrap();
            let v0 = line.get(24..32).unwrap();
            let v1 = line.get(32..40).unwrap();
            let v2 = line.get(40..48).unwrap();
            // dbg!(v0, v1, v2);
            let v0 = parse(v0);
            let v1 = parse(v1);
            let v2 = parse(v2);
            vtx2xyz.push([v0, v1, v2]);
            vtx2idx.push(idx);
        } else if line.starts_with("CTRIA3") {
            assert_eq!(line.len(), 48);
            let _ = line.get(0..8); // CTRIA3
            let _ = line.get(8..16);
            let _ = line.get(16..24); // I don't know what this number is for
            let v0 = line.get(24..32).unwrap().trim();
            let v1 = line.get(32..40).unwrap().trim();
            let v2 = line.get(40..48).unwrap().trim();
            let v0 = v0.parse::<Index>().unwrap();
            let v1 = v1.parse::<Index>().unwrap();
            let v2 = v2.parse::<Index>().unwrap();
            tri2idx.push(v0);
            tri2idx.push(v1);
            tri2idx.push(v2);
        }
    }
    //
    let &num_idx = vtx2idx.iter().max().unwrap();
    let mut idx2vtx = vec![Index::max_value(); num_idx.as_() + 1];
    vtx2idx
        .iter()
        .enumerate()
        .for_each(|(vtx, &idx)| idx2vtx[idx.as_()] = vtx.as_());
    let tri2vtx = tri2idx
        .chunks(3)
        .map(|c| {
            [
                idx2vtx[c[0].as_()],
                idx2vtx[c[1].as_()],
                idx2vtx[c[2].as_()],
            ]
        })
        .collect::<Vec<[Index; 3]>>();
    (tri2vtx, vtx2xyz)
}
