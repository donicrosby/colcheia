//! Weight loading from the safetensors checkpoint.
//!
//! The loader itself (`SafetensorsStore` with the `model.encoder.` key remap,
//! the `k_proj` bias skip and the F16 identity path) is implemented by the
//! weight-loader package of the milestone; this module is the declared home for
//! it (spec `spec/m1-whisper-encoder.md` §2.3, §5).
