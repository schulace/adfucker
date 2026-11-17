# OCR text branch (removed 2026-11-17)

EAST-style text finder + CTC reader on WGSL kernels, brand from the read string against a
lexicon of library brand names. Removed from the pipeline after it gave no measurable gain on
bench / eval_curved_fg / eval_curved_proc at 100-150 ms per keyframe (see
reports/autonomous_session.md). Kept here, unbuilt, in the layout it had in the workspace:
crates/{detect,gpu}/src/text.rs, shaders text_conv / text_crop, the text_eval example,
the ml/ training scripts, the Windows launchers and the trained weights (models/).
Re-adding it needs the Detector hooks (set_text, text_detections, DetectionSource::Text)
and the `--text` CLI options back.
