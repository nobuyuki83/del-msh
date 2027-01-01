//! methods for PC2 (Point Cache 2) files
//!
//! PC2 stores the vertex positions of an animated mesh whose topology is fixed.
//! In Blender, import the mesh of the initial shape (e.g., Wavefront OBJ) and play the PC2 file
//! with the `Mesh Cache` modifier. The vertex order and the coordinate system need to be the same
//! in the mesh and in the PC2 file.
//!
//! With `Time Mode: Frame` (default), Blender ignores the start frame and the sampling interval in
//! the header. The first sample is played at `Frame Start` of the modifier, which is 0 by default.
//!
//! All the values are little endian:
//!
//! | offset | type       | content                           |
//! | ------ | ---------- | --------------------------------- |
//! | 0      | `[u8; 12]` | `"POINTCACHE2\0"`                 |
//! | 12     | `i32`      | version (1)                       |
//! | 16     | `i32`      | number of vertices                |
//! | 20     | `f32`      | start frame                       |
//! | 24     | `f32`      | sampling interval in frames       |
//! | 28     | `i32`      | number of samples                 |
//! | 32     | `[f32]`    | `xyz[i_sample][i_vtx][i_dim]`     |

use anyhow::Context;
use std::io::{Seek, SeekFrom, Write};

/// offset of the number of samples in the header
const OFFSET_NUM_SAMPLE: u64 = 28;

/// Write a PC2 file frame by frame, without knowing the number of frames in advance.
///
/// The number of frames in the header stays zero until [`Writer::finish`] is called.
///
/// ```no_run
/// # fn main() -> anyhow::Result<()> {
/// let mut vtx2xyz = vec![0f32, 0., 0., 1., 0., 0., 0., 1., 0.];
/// let mut cache = del_msh_cpu::io::pc2::Writer::new("output.pc2", vtx2xyz.len() / 3, 1.0, 1.0)?;
/// for _i_frame in 0..300 {
///     vtx2xyz.iter_mut().for_each(|v| *v += 0.01); // simulation step
///     cache.write_frame(&vtx2xyz)?;
/// }
/// cache.finish()?;
/// # Ok(())
/// # }
/// ```
pub struct Writer {
    writer: std::io::BufWriter<std::fs::File>,
    num_vtx: usize,
    num_frame: i32,
}

impl Writer {
    /// Create the file and write the header
    /// * `file_path` - path to the file
    /// * `num_vtx` - number of vertices, the same for all the frames
    /// * `start_frame` - frame at which the first sample is played
    /// * `sample_rate` - interval between the samples in frames
    pub fn new<P: AsRef<std::path::Path>>(
        file_path: P,
        num_vtx: usize,
        start_frame: f32,
        sample_rate: f32,
    ) -> anyhow::Result<Self> {
        let num_vtx_i32 = i32::try_from(num_vtx).context("too many vertices for PC2")?;
        let mut writer = std::io::BufWriter::new(std::fs::File::create(file_path)?);
        writer.write_all(b"POINTCACHE2\0")?;
        writer.write_all(&1i32.to_le_bytes())?;
        writer.write_all(&num_vtx_i32.to_le_bytes())?;
        writer.write_all(&start_frame.to_le_bytes())?;
        writer.write_all(&sample_rate.to_le_bytes())?;
        writer.write_all(&0i32.to_le_bytes())?; // overwritten in `finish`
        Ok(Self {
            writer,
            num_vtx,
            num_frame: 0,
        })
    }

    /// Append the vertex positions of one frame
    /// * `vtx2xyz` - flat array of 3D coordinates, saved in single precision
    pub fn write_frame<Real>(&mut self, vtx2xyz: &[Real]) -> anyhow::Result<()>
    where
        Real: num_traits::AsPrimitive<f32>,
    {
        anyhow::ensure!(
            vtx2xyz.len() == self.num_vtx * 3,
            "the length of vtx2xyz should be {} (3 x {} vertices), but got {}",
            self.num_vtx * 3,
            self.num_vtx,
            vtx2xyz.len()
        );
        let num_frame = self
            .num_frame
            .checked_add(1)
            .context("too many frames for PC2")?;
        for v in vtx2xyz {
            self.writer.write_all(&v.as_().to_le_bytes())?;
        }
        self.num_frame = num_frame;
        Ok(())
    }

    /// Write the number of frames in the header and close the file
    pub fn finish(mut self) -> anyhow::Result<()> {
        self.writer.seek(SeekFrom::Start(OFFSET_NUM_SAMPLE))?;
        self.writer.write_all(&self.num_frame.to_le_bytes())?;
        self.writer.flush()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    fn temp_path(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("del_msh_pc2_{name}_{}.pc2", std::process::id()))
    }

    #[test]
    fn header_and_frames() -> anyhow::Result<()> {
        let path = temp_path("frames");
        let frame0 = [0f32, 1., 2., 3., 4., 5.];
        let frame1 = [0.5f64, -1.5, 2.5, -3.5, 4.5, -5.5];
        let mut writer = super::Writer::new(&path, 2, 1.0, 0.5)?;
        writer.write_frame(&frame0)?;
        writer.write_frame(&frame1)?;
        writer.finish()?;
        let bytes = std::fs::read(&path)?;
        std::fs::remove_file(&path)?;
        //
        let mut expected = b"POINTCACHE2\0".to_vec();
        expected.extend([1, 0, 0, 0]); // version
        expected.extend([2, 0, 0, 0]); // number of vertices
        expected.extend([0, 0, 0x80, 0x3f]); // start frame: 1.0
        expected.extend([0, 0, 0, 0x3f]); // sample rate: 0.5
        expected.extend([2, 0, 0, 0]); // number of samples
        assert_eq!(expected.len(), 32);
        expected.extend(frame0.iter().flat_map(|v| v.to_le_bytes()));
        expected.extend(frame1.iter().flat_map(|v| (*v as f32).to_le_bytes()));
        assert_eq!(bytes, expected);
        Ok(())
    }

    #[test]
    fn wrong_length_is_error_and_not_written() -> anyhow::Result<()> {
        let path = temp_path("wrong_length");
        let mut writer = super::Writer::new(&path, 2, 1.0, 1.0)?;
        assert!(writer.write_frame(&[0f32; 3]).is_err());
        assert!(writer.write_frame(&[0f32; 9]).is_err());
        writer.finish()?;
        let bytes = std::fs::read(&path)?;
        std::fs::remove_file(&path)?;
        assert_eq!(bytes.len(), 32);
        assert_eq!(bytes[28..32], [0; 4]);
        Ok(())
    }
}
