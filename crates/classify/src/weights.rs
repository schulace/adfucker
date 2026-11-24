//! safetensors files read whole into host memory (the exported model files are small).

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use safetensors::{Dtype, SafeTensors};

pub struct SafetensorsFile {
    path: PathBuf,
    bytes: Vec<u8>,
}

/// A host tensor: shape and row-major values.
pub struct HostTensor<T> {
    pub shape: Vec<usize>,
    pub data: Vec<T>,
}

impl SafetensorsFile {
    pub fn open(path: &Path) -> Result<SafetensorsFile> {
        let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        SafetensorsFile::from_bytes(path, bytes)
    }

    /// A safetensors file already in memory; `name` is used in error messages.
    pub fn from_bytes(name: &Path, bytes: Vec<u8>) -> Result<SafetensorsFile> {
        SafeTensors::deserialize(&bytes).with_context(|| format!("parsing {}", name.display()))?;
        Ok(SafetensorsFile { path: name.to_path_buf(), bytes })
    }

    fn view(&self, name: &str, want: Dtype) -> Result<(Vec<usize>, &[u8])> {
        let st = SafeTensors::deserialize(&self.bytes).expect("parsed in open");
        let v = st.tensor(name).with_context(|| format!("{}: no tensor {name:?}", self.path.display()))?;
        if v.dtype() != want {
            bail!("{}: tensor {name:?} is {:?}, expected {want:?}", self.path.display(), v.dtype());
        }
        Ok((v.shape().to_vec(), v.data()))
    }

    pub fn f32(&self, name: &str) -> Result<HostTensor<f32>> {
        let (shape, raw) = self.view(name, Dtype::F32)?;
        Ok(HostTensor { shape, data: raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect() })
    }

    pub fn i32(&self, name: &str) -> Result<HostTensor<i32>> {
        let (shape, raw) = self.view(name, Dtype::I32)?;
        Ok(HostTensor { shape, data: raw.chunks_exact(4).map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect() })
    }

    pub fn u8(&self, name: &str) -> Result<HostTensor<u8>> {
        let (shape, raw) = self.view(name, Dtype::U8)?;
        Ok(HostTensor { shape, data: raw.to_vec() })
    }
}
