//! The executor's engine startup: registers a served architecture, loads its
//! engine from the checkpoint source and resolves the engine typed.

use crate::{Architecture, ArchitectureId, ArchitectureRegistry, CheckpointSource, ExecutorError};

/// Registers a served architecture and loads its engine from a checkpoint
/// source in the one order startup takes.
///
/// A load runs the architecture's own configure-before-load order, so a caller
/// that starts through this type can never create a tensor before the device
/// settings are settled. The start also allocates the architecture's one
/// cache slot through the trait, and every slot borrow resets it for the
/// request that follows.
#[derive(Default)]
pub struct EngineStartup {
    registry: ArchitectureRegistry,
}

impl EngineStartup {
    /// Create an engine startup with no architecture registered.
    pub fn new() -> Self {
        Self::default()
    }

    /// Register `architecture` under its identifier.
    ///
    /// # Errors
    ///
    /// Returns [`ExecutorError::DuplicateArchitecture`] when the identifier is
    /// already registered; the duplicate is refused before any load runs.
    pub fn register<A: Architecture>(&mut self, architecture: A) -> Result<(), ExecutorError> {
        self.registry.register(architecture)
    }

    /// Load the architecture registered under `id` from `source`, allocate
    /// its one cache slot through the architecture trait and resolve its
    /// engine typed by the architecture that loaded it.
    ///
    /// # Errors
    ///
    /// Returns [`ExecutorError::UnknownArchitecture`] when `id` is not
    /// registered, [`ExecutorError::ArchitectureLoad`] when the architecture
    /// refuses the source — with the architecture's typed refusal as its
    /// source — [`ExecutorError::CacheAllocation`] when the slot allocation
    /// is refused, and the registry's typed refusal when `A` did not load the
    /// engine.
    pub fn start<A: Architecture>(
        &mut self,
        id: &ArchitectureId,
        source: &CheckpointSource,
    ) -> Result<&mut A::Engine, ExecutorError> {
        self.registry.load(id, source)?;
        self.registry.allocate_cache::<A>(id)?;
        self.registry.engine::<A>(id)
    }

    /// Resolve the loaded engine by the architecture's type.
    ///
    /// # Errors
    ///
    /// As [`ArchitectureRegistry::engine`].
    pub fn engine<A: Architecture>(
        &mut self,
        id: &ArchitectureId,
    ) -> Result<&mut A::Engine, ExecutorError> {
        self.registry.engine::<A>(id)
    }

    /// Borrow the architecture's cache slot for one decode, resetting it
    /// first: the committed length returns to zero and the unfilled
    /// positions are re-filled. The reset is the one request-boundary site
    /// and runs behind the architecture trait.
    ///
    /// # Errors
    ///
    /// As [`ArchitectureRegistry::cache`].
    pub fn cache<A: Architecture>(
        &mut self,
        id: &ArchitectureId,
    ) -> Result<&mut A::Cache, ExecutorError> {
        self.registry.cache::<A>(id)
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::time::Duration;

    use super::EngineStartup;
    use crate::{Architecture, ArchitectureId, CheckpointSource, ExecutorError, WarmupShape};

    #[derive(Debug, thiserror::Error)]
    #[error("fake architecture load failed")]
    struct FakeError;

    #[derive(Debug, PartialEq, Eq)]
    struct FakeEngine(u32);

    struct FakeArchitecture {
        id: ArchitectureId,
        fail_load: bool,
    }

    impl FakeArchitecture {
        fn new(id: ArchitectureId, fail_load: bool) -> Self {
            Self { id, fail_load }
        }
    }

    impl Architecture for FakeArchitecture {
        type Engine = FakeEngine;
        type Cache = ();
        type Error = FakeError;

        fn id(&self) -> ArchitectureId {
            self.id.clone()
        }

        fn load(&self, _source: &CheckpointSource) -> Result<Self::Engine, Self::Error> {
            if self.fail_load {
                Err(FakeError)
            } else {
                Ok(FakeEngine(73))
            }
        }

        fn allocate_cache(&self, _engine: &Self::Engine) -> Result<Self::Cache, Self::Error> {
            Ok(())
        }

        fn reset_cache(&self, _cache: &mut Self::Cache) -> Result<(), Self::Error> {
            Ok(())
        }

        fn warmup_shapes(&self, _engine: &Self::Engine) -> Result<Vec<WarmupShape>, Self::Error> {
            Ok(Vec::new())
        }

        fn warmup(
            &self,
            _engine: &mut Self::Engine,
            _cache: &mut Self::Cache,
            _shape: &WarmupShape,
        ) -> Result<Duration, Self::Error> {
            Ok(Duration::ZERO)
        }
    }

    fn local_source() -> CheckpointSource {
        CheckpointSource::Local {
            path: PathBuf::from("checkpoint"),
        }
    }

    #[test]
    fn startup_loads_through_the_registry_and_resolves_the_engine_typed() {
        let id = ArchitectureId::new("fake");
        let mut startup = EngineStartup::new();
        startup
            .register(FakeArchitecture::new(id.clone(), false))
            .expect("registration succeeds");

        let engine = startup
            .start::<FakeArchitecture>(&id, &local_source())
            .expect("load succeeds");

        assert_eq!(engine.0, 73);
        assert_eq!(startup.engine::<FakeArchitecture>(&id).unwrap().0, 73);
        startup
            .cache::<FakeArchitecture>(&id)
            .expect("the start allocated the architecture's cache slot");
    }

    #[test]
    fn startup_refuses_a_duplicate_registration_before_any_load() {
        let id = ArchitectureId::new("fake");
        let mut startup = EngineStartup::new();
        startup
            .register(FakeArchitecture::new(id.clone(), false))
            .expect("first registration succeeds");

        let error = startup
            .register(FakeArchitecture::new(id.clone(), false))
            .expect_err("the duplicate registration is refused");

        assert!(matches!(
            error,
            ExecutorError::DuplicateArchitecture { id: duplicate } if duplicate == id
        ));
        assert!(matches!(
            startup.engine::<FakeArchitecture>(&id),
            Err(ExecutorError::ArchitectureNotLoaded { id: not_loaded }) if not_loaded == id
        ));
    }

    #[test]
    fn startup_load_refusal_carries_the_architecture_typed_error_as_its_source() {
        let id = ArchitectureId::new("fake");
        let mut startup = EngineStartup::new();
        startup
            .register(FakeArchitecture::new(id.clone(), true))
            .expect("registration succeeds");

        let error = startup
            .start::<FakeArchitecture>(&id, &local_source())
            .expect_err("the loader refusal is returned");

        assert!(matches!(error, ExecutorError::ArchitectureLoad { .. }));
        let source = std::error::Error::source(&error).expect("the typed refusal is the source");
        assert!(source.downcast_ref::<FakeError>().is_some());
    }
}
