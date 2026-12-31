use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::error::Error;
use std::time::Duration;

use crate::{Architecture, ArchitectureId, CheckpointSource, ExecutorError, WarmupShape};

trait ErasedArchitecture: Send + Sync {
    fn load(
        &self,
        source: &CheckpointSource,
    ) -> Result<Box<dyn Any + Send + Sync>, Box<dyn Error + Send + Sync>>;
    fn allocate_cache(
        &self,
        engine: &(dyn Any + Send + Sync),
    ) -> Result<Box<dyn Any + Send>, Box<dyn Error + Send + Sync>>;
    fn reset_cache(&self, cache: &mut (dyn Any + Send))
        -> Result<(), Box<dyn Error + Send + Sync>>;
    fn engine_type_id(&self) -> TypeId;

    /// The served shapes the wrapped architecture enumerates from its loaded
    /// engine.
    fn warmup_shapes(
        &self,
        engine: &(dyn Any + Send + Sync),
    ) -> Result<Vec<WarmupShape>, Box<dyn Error + Send + Sync>>;

    /// Run one warm-up bucket of the wrapped architecture.
    fn warmup(
        &self,
        engine: &mut (dyn Any + Send + Sync),
        cache: &mut (dyn Any + Send),
        shape: &WarmupShape,
    ) -> Result<Duration, Box<dyn Error + Send + Sync>>;

    /// The files the wrapped architecture reads from a checkpoint directory.
    fn checkpoint_files(&self) -> &'static [&'static str];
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

    fn allocate_cache(
        &self,
        engine: &(dyn Any + Send + Sync),
    ) -> Result<Box<dyn Any + Send>, Box<dyn Error + Send + Sync>> {
        let engine = engine.downcast_ref::<A::Engine>().ok_or_else(|| {
            Box::new(ExecutorError::ArchitectureMismatch {
                id: Architecture::id(self),
            }) as Box<dyn Error + Send + Sync>
        })?;
        Architecture::allocate_cache(self, engine)
            .map(|cache| Box::new(cache) as Box<dyn Any + Send>)
            .map_err(|error| Box::new(error) as Box<dyn Error + Send + Sync>)
    }

    fn reset_cache(
        &self,
        cache: &mut (dyn Any + Send),
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        let cache = cache.downcast_mut::<A::Cache>().ok_or_else(|| {
            Box::new(ExecutorError::ArchitectureMismatch {
                id: Architecture::id(self),
            }) as Box<dyn Error + Send + Sync>
        })?;
        Architecture::reset_cache(self, cache)
            .map_err(|error| Box::new(error) as Box<dyn Error + Send + Sync>)
    }

    fn engine_type_id(&self) -> TypeId {
        TypeId::of::<A::Engine>()
    }

    fn warmup_shapes(
        &self,
        engine: &(dyn Any + Send + Sync),
    ) -> Result<Vec<WarmupShape>, Box<dyn Error + Send + Sync>> {
        let engine = engine.downcast_ref::<A::Engine>().ok_or_else(|| {
            Box::new(ExecutorError::ArchitectureMismatch {
                id: Architecture::id(self),
            }) as Box<dyn Error + Send + Sync>
        })?;
        Architecture::warmup_shapes(self, engine)
            .map_err(|error| Box::new(error) as Box<dyn Error + Send + Sync>)
    }

    fn warmup(
        &self,
        engine: &mut (dyn Any + Send + Sync),
        cache: &mut (dyn Any + Send),
        shape: &WarmupShape,
    ) -> Result<Duration, Box<dyn Error + Send + Sync>> {
        let engine = engine.downcast_mut::<A::Engine>().ok_or_else(|| {
            Box::new(ExecutorError::ArchitectureMismatch {
                id: Architecture::id(self),
            }) as Box<dyn Error + Send + Sync>
        })?;
        let cache = cache.downcast_mut::<A::Cache>().ok_or_else(|| {
            Box::new(ExecutorError::ArchitectureMismatch {
                id: Architecture::id(self),
            }) as Box<dyn Error + Send + Sync>
        })?;
        Architecture::warmup(self, engine, cache, shape)
            .map_err(|error| Box::new(error) as Box<dyn Error + Send + Sync>)
    }

    fn checkpoint_files(&self) -> &'static [&'static str] {
        Architecture::checkpoint_files(self)
    }
}

struct RegisteredArchitecture {
    architecture: Box<dyn ErasedArchitecture>,
    engine: Option<Box<dyn Any + Send + Sync>>,
    cache: Option<Box<dyn Any + Send>>,
    engine_type: TypeId,
    cache_type: TypeId,
}

impl RegisteredArchitecture {
    fn new<A: Architecture>(architecture: A) -> Self {
        let engine_type = architecture.engine_type_id();
        Self {
            architecture: Box::new(architecture),
            engine: None,
            cache: None,
            engine_type,
            cache_type: TypeId::of::<A::Cache>(),
        }
    }
}

/// Stores architectures by their open identifier and resolves engines by type.
#[derive(Default)]
pub struct ArchitectureRegistry {
    entries: HashMap<ArchitectureId, Box<dyn Any + Send>>,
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

    /// The files the architecture registered under `id` reads from a
    /// checkpoint directory, in the order it reads them.
    ///
    /// # Errors
    ///
    /// Returns [`ExecutorError::UnknownArchitecture`] when `id` is not
    /// registered.
    pub fn checkpoint_files(
        &self,
        id: &ArchitectureId,
    ) -> Result<&'static [&'static str], ExecutorError> {
        let entry = self
            .entries
            .get(id)
            .ok_or_else(|| ExecutorError::UnknownArchitecture { id: id.clone() })?;
        let entry = entry
            .downcast_ref::<RegisteredArchitecture>()
            .ok_or_else(|| ExecutorError::ArchitectureMismatch { id: id.clone() })?;
        Ok(entry.architecture.checkpoint_files())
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

    /// Allocate the architecture's one cache slot from its loaded engine.
    ///
    /// Runs at startup after [`Self::load`], through the architecture trait.
    ///
    /// # Errors
    ///
    /// Returns [`ExecutorError::UnknownArchitecture`] when `id` is not
    /// registered, [`ExecutorError::ArchitectureMismatch`] when `A` did not
    /// load the engine, [`ExecutorError::ArchitectureNotLoaded`] when the
    /// engine has not been loaded, and
    /// [`ExecutorError::CacheAllocation`] with the architecture's typed
    /// refusal as its source when the allocation is refused.
    pub fn allocate_cache<A: Architecture>(
        &mut self,
        id: &ArchitectureId,
    ) -> Result<(), ExecutorError> {
        let entry = self.entry_mut(id)?;
        if entry.engine_type != TypeId::of::<A::Engine>() {
            return Err(ExecutorError::ArchitectureMismatch { id: id.clone() });
        }
        let engine = entry
            .engine
            .as_ref()
            .and_then(|engine| engine.downcast_ref::<A::Engine>())
            .ok_or_else(|| ExecutorError::ArchitectureNotLoaded { id: id.clone() })?;
        let cache = entry
            .architecture
            .allocate_cache(engine)
            .map_err(|source| ExecutorError::CacheAllocation {
                id: id.clone(),
                source,
            })?;
        entry.cache = Some(cache);
        Ok(())
    }

    /// Borrow the architecture's cache slot for one decode, resetting it
    /// first: the committed length returns to zero and the unfilled
    /// positions are re-filled. The reset is the one request-boundary site
    /// and runs behind the architecture trait.
    ///
    /// # Errors
    ///
    /// Returns [`ExecutorError::UnknownArchitecture`] when `id` is not
    /// registered, [`ExecutorError::ArchitectureMismatch`] when the cache
    /// type does not match `A`, [`ExecutorError::CacheNotAllocated`] when no
    /// cache has been allocated for the architecture yet, and
    /// [`ExecutorError::CacheReset`] carrying the architecture's typed
    /// refusal when the reset is refused.
    pub fn cache<A: Architecture>(
        &mut self,
        id: &ArchitectureId,
    ) -> Result<&mut A::Cache, ExecutorError> {
        let entry = self.entry_mut(id)?;
        if entry.cache_type != TypeId::of::<A::Cache>() {
            return Err(ExecutorError::ArchitectureMismatch { id: id.clone() });
        }
        let cache = entry
            .cache
            .as_mut()
            .and_then(|cache| cache.downcast_mut::<A::Cache>())
            .ok_or_else(|| ExecutorError::CacheNotAllocated { id: id.clone() })?;
        entry
            .architecture
            .reset_cache(cache)
            .map_err(|source| ExecutorError::CacheReset {
                id: id.clone(),
                source,
            })?;
        Ok(cache)
    }

    /// Warm every served shape the architecture enumerates: run each bucket
    /// once through the architecture trait, log one metadata-only completion
    /// record with the bucket's wall duration, and reset the cache slot
    /// afterwards.
    ///
    /// The record carries the architecture identifier, the shape name and the
    /// duration only.
    ///
    /// # Errors
    ///
    /// Returns [`ExecutorError::UnknownArchitecture`] when `id` is not
    /// registered, [`ExecutorError::ArchitectureMismatch`] when the engine or
    /// cache type does not match `A`, [`ExecutorError::ArchitectureNotLoaded`]
    /// when the engine has not been loaded, [`ExecutorError::CacheNotAllocated`]
    /// when no cache has been allocated yet, [`ExecutorError::WarmupShapes`]
    /// carrying the architecture's typed refusal when the shape enumeration
    /// fails, [`ExecutorError::Warmup`] naming the shape and carrying the
    /// architecture's typed refusal when a bucket fails, and
    /// [`ExecutorError::CacheReset`] when the closing reset is refused.
    pub fn warmup<A: Architecture>(&mut self, id: &ArchitectureId) -> Result<(), ExecutorError> {
        let entry = self.entry_mut(id)?;
        if entry.engine_type != TypeId::of::<A::Engine>()
            || entry.cache_type != TypeId::of::<A::Cache>()
        {
            return Err(ExecutorError::ArchitectureMismatch { id: id.clone() });
        }
        let engine = entry
            .engine
            .as_mut()
            .and_then(|engine| engine.downcast_mut::<A::Engine>())
            .ok_or_else(|| ExecutorError::ArchitectureNotLoaded { id: id.clone() })?;
        let cache = entry
            .cache
            .as_mut()
            .and_then(|cache| cache.downcast_mut::<A::Cache>())
            .ok_or_else(|| ExecutorError::CacheNotAllocated { id: id.clone() })?;
        let shapes = entry.architecture.warmup_shapes(engine).map_err(|source| {
            ExecutorError::WarmupShapes {
                id: id.clone(),
                source,
            }
        })?;
        for shape in &shapes {
            let duration = entry
                .architecture
                .warmup(engine, cache, shape)
                .map_err(|source| ExecutorError::Warmup {
                    id: id.clone(),
                    shape: shape.clone(),
                    source,
                })?;
            tracing::info!(
                target: module_path!(),
                architecture = %id,
                shape = shape.as_str(),
                duration_us = duration.as_micros() as u64,
            );
        }
        entry
            .architecture
            .reset_cache(cache)
            .map_err(|source| ExecutorError::CacheReset {
                id: id.clone(),
                source,
            })?;
        Ok(())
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
        fn checkpoint_files(&self) -> &'static [&'static str] {
            &[]
        }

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

    struct OtherEngine;

    struct OtherArchitecture {
        id: ArchitectureId,
    }

    impl Architecture for OtherArchitecture {
        fn checkpoint_files(&self) -> &'static [&'static str] {
            &[]
        }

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

    /// A fake whose cache slot is a counter: the allocation hands out a
    /// non-zero slot and the reset returns it to zero, so a test can prove
    /// the reset runs behind the trait at every borrow.
    struct CountingArchitecture {
        id: ArchitectureId,
    }

    impl Architecture for CountingArchitecture {
        fn checkpoint_files(&self) -> &'static [&'static str] {
            &[]
        }

        type Engine = FakeEngine;
        type Cache = u32;
        type Error = FakeError;

        fn id(&self) -> ArchitectureId {
            self.id.clone()
        }

        fn load(&self, _source: &CheckpointSource) -> Result<Self::Engine, Self::Error> {
            Ok(FakeEngine(73))
        }

        fn allocate_cache(&self, _engine: &Self::Engine) -> Result<Self::Cache, Self::Error> {
            Ok(7)
        }

        fn reset_cache(&self, cache: &mut Self::Cache) -> Result<(), Self::Error> {
            *cache = 0;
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

    #[test]
    fn the_slot_allocates_once_at_load_and_resets_at_every_borrow() {
        let id = ArchitectureId::new("counting");
        let mut registry = ArchitectureRegistry::new();
        registry
            .register(CountingArchitecture { id: id.clone() })
            .expect("registration succeeds");
        registry.load(&id, &local_source()).expect("load succeeds");

        assert!(
            matches!(
                registry.cache::<CountingArchitecture>(&id),
                Err(ExecutorError::CacheNotAllocated { .. })
            ),
            "no slot exists before the allocation"
        );
        registry
            .allocate_cache::<CountingArchitecture>(&id)
            .expect("the startup allocation succeeds");

        assert_eq!(
            *registry
                .cache::<CountingArchitecture>(&id)
                .expect("the slot resolves"),
            0,
            "the borrow resets the allocated slot"
        );
        *registry
            .cache::<CountingArchitecture>(&id)
            .expect("the slot resolves for the request") = 9;
        assert_eq!(
            *registry
                .cache::<CountingArchitecture>(&id)
                .expect("the next request's slot resolves"),
            0,
            "every borrow resets the slot the previous request used"
        );
    }
}
