use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::error::Error;

use crate::{Architecture, ArchitectureId, CheckpointSource, ExecutorError};

trait ErasedArchitecture: Send + Sync {
    fn load(
        &self,
        source: &CheckpointSource,
    ) -> Result<Box<dyn Any + Send + Sync>, Box<dyn Error + Send + Sync>>;
    fn engine_type_id(&self) -> TypeId;
}

impl<A: Architecture> ErasedArchitecture for A {
    fn load(
        &self,
        source: &CheckpointSource,
    ) -> Result<Box<dyn Any + Send + Sync>, Box<dyn Error + Send + Sync>> {
        Architecture::load(self, source)
            .map(|engine| Box::new(engine) as Box<dyn Any + Send + Sync>)
            .map_err(|error| Box::new(error) as Box<dyn Error + Send + Sync>)
    }

    fn engine_type_id(&self) -> TypeId {
        TypeId::of::<A::Engine>()
    }
}

struct RegisteredArchitecture {
    architecture: Box<dyn ErasedArchitecture>,
    engine: Option<Box<dyn Any + Send + Sync>>,
    engine_type: TypeId,
}

impl RegisteredArchitecture {
    fn new<A: Architecture>(architecture: A) -> Self {
        let engine_type = architecture.engine_type_id();
        Self {
            architecture: Box::new(architecture),
            engine: None,
            engine_type,
        }
    }
}

/// Stores architectures by their open identifier and resolves engines by type.
#[derive(Default)]
pub struct ArchitectureRegistry {
    entries: HashMap<ArchitectureId, Box<dyn Any + Send + Sync>>,
}

impl ArchitectureRegistry {
    /// Create an empty architecture registry.
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register<A: Architecture>(&mut self, architecture: A) -> Result<(), ExecutorError> {
        let id = architecture.id();
        if self.entries.contains_key(&id) {
            return Err(ExecutorError::DuplicateArchitecture { id });
        }

        self.entries
            .insert(id, Box::new(RegisteredArchitecture::new(architecture)));
        Ok(())
    }

    pub fn load(
        &mut self,
        id: &ArchitectureId,
        source: &CheckpointSource,
    ) -> Result<(), ExecutorError> {
        let entry = self.entry_mut(id)?;
        let engine =
            entry
                .architecture
                .load(source)
                .map_err(|source| ExecutorError::ArchitectureLoad {
                    id: id.clone(),
                    source,
                })?;
        entry.engine = Some(engine);
        Ok(())
    }

    pub fn engine<A: Architecture>(
        &mut self,
        id: &ArchitectureId,
    ) -> Result<&mut A::Engine, ExecutorError> {
        let entry = self.entry_mut(id)?;
        if entry.engine_type != TypeId::of::<A::Engine>() {
            return Err(ExecutorError::ArchitectureMismatch { id: id.clone() });
        }

        entry
            .engine
            .as_mut()
            .and_then(|engine| engine.downcast_mut::<A::Engine>())
            .ok_or_else(|| ExecutorError::ArchitectureNotLoaded { id: id.clone() })
    }

    fn entry_mut(
        &mut self,
        id: &ArchitectureId,
    ) -> Result<&mut RegisteredArchitecture, ExecutorError> {
        let entry = self
            .entries
            .get_mut(id)
            .ok_or_else(|| ExecutorError::UnknownArchitecture { id: id.clone() })?;
        entry
            .downcast_mut::<RegisteredArchitecture>()
            .ok_or_else(|| ExecutorError::ArchitectureMismatch { id: id.clone() })
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::time::Duration;

    use super::ArchitectureRegistry;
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

    struct OtherEngine;

    struct OtherArchitecture {
        id: ArchitectureId,
    }

    impl Architecture for OtherArchitecture {
        type Engine = OtherEngine;
        type Cache = ();
        type Error = FakeError;

        fn id(&self) -> ArchitectureId {
            self.id.clone()
        }

        fn load(&self, _source: &CheckpointSource) -> Result<Self::Engine, Self::Error> {
            Ok(OtherEngine)
        }

        fn allocate_cache(&self, _engine: &Self::Engine) -> Result<Self::Cache, Self::Error> {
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
    fn registered_architecture_loads_and_resolves_its_sentinel_engine() {
        let id = ArchitectureId::new("fake");
        let mut registry = ArchitectureRegistry::new();
        registry
            .register(FakeArchitecture::new(id.clone(), false))
            .expect("registration succeeds");

        registry.load(&id, &local_source()).expect("load succeeds");
        assert_eq!(registry.engine::<FakeArchitecture>(&id).unwrap().0, 73);
    }

    #[test]
    fn duplicate_architecture_id_is_refused() {
        let id = ArchitectureId::new("fake");
        let mut registry = ArchitectureRegistry::new();
        registry
            .register(FakeArchitecture::new(id.clone(), false))
            .expect("first registration succeeds");

        assert!(matches!(
            registry.register(FakeArchitecture::new(id.clone(), false)),
            Err(ExecutorError::DuplicateArchitecture { id: duplicate }) if duplicate == id
        ));
    }

    #[test]
    fn engine_lookup_with_another_type_is_refused() {
        let id = ArchitectureId::new("fake");
        let mut registry = ArchitectureRegistry::new();
        registry
            .register(FakeArchitecture::new(id.clone(), false))
            .expect("registration succeeds");
        registry.load(&id, &local_source()).expect("load succeeds");

        assert!(matches!(
            registry.engine::<OtherArchitecture>(&id),
            Err(ExecutorError::ArchitectureMismatch { id: mismatch }) if mismatch == id
        ));
    }

    #[test]
    fn unknown_architecture_is_refused() {
        let id = ArchitectureId::new("missing");
        let mut registry = ArchitectureRegistry::new();

        assert!(matches!(
            registry.load(&id, &local_source()),
            Err(ExecutorError::UnknownArchitecture { id: unknown }) if unknown == id
        ));
    }

    #[test]
    fn architecture_load_error_is_preserved_as_the_source() {
        let id = ArchitectureId::new("fake");
        let mut registry = ArchitectureRegistry::new();
        registry
            .register(FakeArchitecture::new(id.clone(), true))
            .expect("registration succeeds");

        let error = registry
            .load(&id, &local_source())
            .expect_err("loader failure is refused");
        let source = std::error::Error::source(&error).expect("source is preserved");
        assert!(source.downcast_ref::<FakeError>().is_some());
        assert!(matches!(error, ExecutorError::ArchitectureLoad { .. }));
    }

    #[test]
    fn engine_lookup_before_loading_is_refused() {
        let id = ArchitectureId::new("fake");
        let mut registry = ArchitectureRegistry::new();
        registry
            .register(FakeArchitecture::new(id.clone(), false))
            .expect("registration succeeds");

        assert!(matches!(
            registry.engine::<FakeArchitecture>(&id),
            Err(ExecutorError::ArchitectureNotLoaded { id: not_loaded }) if not_loaded == id
        ));
    }
}
