//! The talker decoder from the checkpoint's architecture record.

pub mod attention;
pub mod decoder;
pub mod embedding;
pub mod rotary;
pub mod shape;
pub mod weights;

pub use attention::TalkerAttention;
pub use decoder::{TalkerDecoder, TalkerDecoderLayer, TalkerMlp, TalkerModel};
pub use embedding::{TalkerTextProjection, Track};
pub use rotary::{position_rows, TalkerRotary};
pub use shape::TalkerShape;
pub use weights::{key_remapper, load_decoder, remap_key};
