//! Minimal NumPy `.npz` writer (uncompressed zip of `.npy` arrays), read by `np.load`.
//! Little-endian 1-d columns and one u8 image block, enough for the stage-2 crop shards.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::iter::repeat_n;
use std::path::Path;

use anyhow::{ensure, Result};
use zip::write::FileOptions;
use zip::{CompressionMethod, ZipArchive, ZipWriter};

/// Element types of the columns we write.
pub trait NpyElem: Copy {
    /// NumPy dtype string.
    const DESCR: &'static str;
    fn put(self, out: &mut Vec<u8>);
}

impl NpyElem for u8 {
    const DESCR: &'static str = "|u1";
    fn put(self, out: &mut Vec<u8>) {
        out.push(self);
    }
}

impl NpyElem for i8 {
    const DESCR: &'static str = "|i1";
    fn put(self, out: &mut Vec<u8>) {
        out.extend(self.to_le_bytes());
    }
}

impl NpyElem for i16 {
    const DESCR: &'static str = "<i2";
    fn put(self, out: &mut Vec<u8>) {
        out.extend(self.to_le_bytes());
    }
}

impl NpyElem for f32 {
    const DESCR: &'static str = "<f4";
    fn put(self, out: &mut Vec<u8>) {
        out.extend(self.to_le_bytes());
    }
}

/// `.npy` v1.0 header for an array of `descr` with `shape` (C order), padded to 64 bytes.
fn npy_header(descr: &str, shape: &[usize]) -> Vec<u8> {
    let dims = match shape {
        [n] => format!("({n},)"),
        _ => format!("({})", shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(", ")),
    };
    let mut dict = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {dims}, }}");
    let unpadded = 10 + dict.len() + 1;
    dict.extend(repeat_n(' ', unpadded.next_multiple_of(64) - unpadded));
    dict.push('\n');
    let mut h = b"\x93NUMPY\x01\x00".to_vec();
    h.extend((dict.len() as u16).to_le_bytes());
    h.extend(dict.as_bytes());
    h
}

/// Byte size of the `.npy` member for `shape` of `descr` with `elem_size`-byte elements.
pub fn npy_size(descr: &str, shape: &[usize], elem_size: usize) -> u64 {
    (npy_header(descr, shape).len() + shape.iter().product::<usize>() * elem_size) as u64
}

pub struct NpzWriter {
    zip: ZipWriter<BufWriter<File>>,
}

impl NpzWriter {
    pub fn create(path: &Path) -> Result<NpzWriter> {
        Ok(NpzWriter { zip: ZipWriter::new(BufWriter::new(File::create(path)?)) })
    }

    fn member(&mut self, name: &str, header: &[u8], data: &[u8]) -> Result<()> {
        let opts = FileOptions::default().compression_method(CompressionMethod::Stored).large_file(true);
        self.zip.start_file(format!("{name}.npy"), opts)?;
        self.zip.write_all(header)?;
        self.zip.write_all(data)?;
        Ok(())
    }

    /// A 1-d column.
    pub fn column<T: NpyElem>(&mut self, name: &str, v: &[T]) -> Result<()> {
        self.array(name, &[v.len()], v)
    }

    /// An array of `shape` (row-major).
    pub fn array<T: NpyElem>(&mut self, name: &str, shape: &[usize], v: &[T]) -> Result<()> {
        ensure!(shape.iter().product::<usize>() == v.len(), "{name}: {} values for shape {shape:?}", v.len());
        let mut data = Vec::with_capacity(v.len() * 4);
        for &x in v {
            x.put(&mut data);
        }
        self.member(name, &npy_header(T::DESCR, shape), &data)
    }

    /// A u8 array of `shape` (row-major) from raw bytes.
    pub fn bytes(&mut self, name: &str, shape: &[usize], data: &[u8]) -> Result<()> {
        ensure!(shape.iter().product::<usize>() == data.len(), "{name}: {} bytes for shape {shape:?}", data.len());
        self.member(name, &npy_header(u8::DESCR, shape), data)
    }

    pub fn finish(mut self) -> Result<()> {
        let mut w = self.zip.finish()?;
        w.flush()?;
        w.get_ref().sync_all()?;
        Ok(())
    }
}

/// Sizes of the members of an `.npz` (name without `.npy`, bytes), for verification.
pub fn member_sizes(path: &Path) -> Result<Vec<(String, u64)>> {
    let mut z = ZipArchive::new(File::open(path)?)?;
    (0..z.len()).map(|i| {
        let f = z.by_index(i)?;
        Ok((f.name().trim_end_matches(".npy").to_string(), f.size()))
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headers_are_64_byte_aligned() {
        for shape in [&[0usize][..], &[7], &[3, 128, 128, 3], &[123456, 128, 128, 3]] {
            let h = npy_header("<f4", shape);
            assert_eq!(h.len() % 64, 0);
            assert_eq!(*h.last().unwrap(), b'\n');
        }
        assert!(String::from_utf8_lossy(&npy_header("|i1", &[5])).contains("'shape': (5,)"));
    }
}
