//! Qwen3-TTS 12 Hz model configuration and synthesis components.

pub mod architecture;
pub mod checkpoint;
pub mod config;
pub mod error;
pub mod frame_loop;
pub mod prompt;
pub mod sampling;
pub mod talker;
pub mod text_tokenizer;

pub use architecture::ARCHITECTURE_ID;
