//! Generates the segmenter's Burn code from model/segmenter.onnx (exported by ml/seg_export.py),
//! with the weights embedded in the binary.

use burn_onnx::{LoadStrategy, ModelGen};

fn main() {
    println!("cargo:rerun-if-changed=model/segmenter.onnx");
    ModelGen::new().input("model/segmenter.onnx").out_dir("model/").load_strategy(LoadStrategy::Embedded).run_from_script();
}
