//! Shared decoder layers: the incremental key/value cache, the direct
//! attention launch and the fused LayerNorm kernel.
//!
//! The crate names no model and depends on no model crate; callers map their
//! configuration records to the modules' plain parameters.

pub mod attention_direct;
pub mod cache;
pub mod layernorm_direct;
