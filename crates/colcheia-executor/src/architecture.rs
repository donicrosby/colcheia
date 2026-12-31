use std::time::Duration;

use crate::CheckpointSource;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ArchitectureId(String);

impl ArchitectureId {
    /// Create an architecture identifier.
    pub fn new(name: impl Into<String>) -> Self {
        Self(name.into())
    }

    /// Return the identifier's name.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Display for ArchitectureId {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// A stable name for a shape warmed before serving requests.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct WarmupShape(String);

impl WarmupShape {
    /// Create a warm-up shape name.
    pub fn new(name: impl Into<String>) -> Self {
        Self(name.into())
    }

    /// Return the shape's name.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Display for WarmupShape {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Operations an application provides for one served architecture.
pub trait Architecture: Send + Sync + 'static {
    /// The loaded architecture-specific engine.
    type Engine: Send + Sync + 'static;
    /// The architecture-specific cache slot.
    type Cache: Send + 'static;
    /// The typed error returned by architecture operations.
    type Error: std::error::Error + Send + Sync + 'static;

    /// Return the identifier used to register this architecture.
    fn id(&self) -> ArchitectureId;

    /// The files this architecture reads from a checkpoint directory, in the
    /// order it reads them.
    ///
    /// A remote checkpoint source is resolved through these names before the
    /// load: a checkpoint loader makes exactly these files present in the
    /// directory the architecture's own loader then reads.
    fn checkpoint_files(&self) -> &'static [&'static str];

    /// Load the engine from a checkpoint source.
    fn load(&self, source: &CheckpointSource) -> Result<Self::Engine, Self::Error>;

    /// Allocate one cache slot for a loaded engine.
    fn allocate_cache(&self, engine: &Self::Engine) -> Result<Self::Cache, Self::Error>;

    /// Reset the allocated cache slot for the next decode: the committed
    /// length returns to zero and the unfilled positions are re-filled.
    fn reset_cache(&self, cache: &mut Self::Cache) -> Result<(), Self::Error>;

    /// Enumerate the served shapes that must be warmed before serving.
    fn warmup_shapes(&self, engine: &Self::Engine) -> Result<Vec<WarmupShape>, Self::Error>;

    /// Run one warm-up shape and return its elapsed time.
    fn warmup(
        &self,
        engine: &mut Self::Engine,
        cache: &mut Self::Cache,
        shape: &WarmupShape,
    ) -> Result<Duration, Self::Error>;
}
