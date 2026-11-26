//! The segmenter export (data/models/seg_closed_hr_kd, or BRANDMASK_SEG_EXPORT) on its PyTorch
//! reference (reference.safetensors: input, prob), with Burn's graph and with the fused graph
//! on brandmask's convolution kernel (`SegNet::set_kernel_conv`).

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use brandmask_gpu::GpuContext;
use brandmask_segment::{BurnSegNet, SegNet};

fn export_dir() -> Option<PathBuf> {
    let dir = std::env::var("BRANDMASK_SEG_EXPORT").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/models/seg_closed_hr_kd"));
    // LFS pointer files are ~130 bytes
    let ok = dir.join("segmenter.json").exists() && ["segmenter.safetensors", "reference.safetensors"].iter().all(|f| fs::metadata(dir.join(f)).is_ok_and(|m| m.len() > 1000));
    if !ok {
        eprintln!("no segmenter export with a reference in {} (Git LFS pointers?); skipping", dir.display());
    }
    ok.then_some(dir)
}

fn f32s(st: &safetensors::SafeTensors, name: &str) -> Vec<f32> {
    st.tensor(name).unwrap().data().chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
}

#[test]
fn kernel_graph_matches_burn_and_the_pytorch_reference() {
    let Some(dir) = export_dir() else { return };
    let ctx = Arc::new(GpuContext::new().unwrap());
    let net = BurnSegNet::from_export(&ctx, &fs::read(dir.join("segmenter.safetensors")).unwrap(), &fs::read_to_string(dir.join("segmenter.json")).unwrap()).unwrap();
    let bytes = fs::read(dir.join("reference.safetensors")).unwrap();
    let r = safetensors::SafeTensors::deserialize(&bytes).unwrap();
    let (input, want) = (f32s(&r, "input"), f32s(&r, "prob"));
    let run = |kernel: bool| -> Vec<f32> {
        assert_eq!(net.set_kernel_conv(kernel), kernel);
        let x = net.new_input().unwrap();
        ctx.write(&x.buffer.handle, &input);
        let out = net.run(x).unwrap();
        ctx.read(&out.handle, want.len()).unwrap()
    };
    let max_diff = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    let burn = run(false);
    let kernel = run(true);
    let (db, dk, dbk) = (max_diff(&burn, &want), max_diff(&kernel, &want), max_diff(&kernel, &burn));
    eprintln!("max |prob - pytorch|: burn {db:.2e}, kernel {dk:.2e}; max |kernel - burn| {dbk:.2e} ({} values)", want.len());
    assert!(db < 1e-4 && dk < 1e-4 && dbk < 1e-4, "burn {db:.2e}, kernel {dk:.2e}, kernel vs burn {dbk:.2e}");
}
