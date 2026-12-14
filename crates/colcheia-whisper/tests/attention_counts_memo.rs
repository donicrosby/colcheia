//! The counts hoist's proof, in two parts. The host tests exercise the memo's
//! logic with an injected builder that counts its calls — no device, no
//! backend, so they run in the plain host test command. The ignored device
//! test asserts the production memo's reused tensor is byte-identical to
//! `PlainTensor::of_u32s`'s output; a CubeCL client exists only with the
//! device, so it runs in the numerics guard's container, never on the host.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use burn::cubecl::client::Client;
use burn::cubecl::server::CopyDescriptor;
use burn::tensor::{DType, Device, Tensor};
use burn_cubecl::CubeBackend;
use colcheia_whisper::attention_direct::{counts, CountsMemo};
use cubek::matmul::kernels::tensor::PlainTensor;

/// A builder that counts its calls per key and hands out a fresh value each
/// call, so a hit is told from a rebuild by both the count and the value.
#[derive(Default)]
struct CountingBuilder {
    builds: HashMap<u64, usize>,
    next: u64,
}

impl CountingBuilder {
    fn build(&mut self, key: u64) -> u64 {
        *self.builds.entry(key).or_insert(0) += 1;
        self.next += 1;
        self.next
    }

    fn builds_for(&self, key: u64) -> usize {
        self.builds.get(&key).copied().unwrap_or(0)
    }
}

/// The same key returns the held value without a rebuild.
#[test]
fn same_key_returns_the_same_value_without_a_rebuild() {
    let mut memo = CountsMemo::new(4);
    let mut builder = CountingBuilder::default();
    let first = memo.get_or_build(7, || builder.build(7));
    let second = memo.get_or_build(7, || builder.build(7));
    assert_eq!(first, second, "a hit returns the held value");
    assert_eq!(builder.builds_for(7), 1, "a hit does not rebuild");
    assert_eq!(memo.len(), 1, "one key is one entry");
}

/// Another key builds its own value.
#[test]
fn another_key_rebuilds() {
    let mut memo = CountsMemo::new(4);
    let mut builder = CountingBuilder::default();
    let first = memo.get_or_build(7, || builder.build(7));
    let other = memo.get_or_build(9, || builder.build(9));
    assert_ne!(first, other, "another key builds its own value");
    assert_eq!(builder.builds_for(7), 1);
    assert_eq!(builder.builds_for(9), 1);
    assert_eq!(memo.len(), 2, "two keys are two entries");
}

/// A capped memo evicts its least-recently-used entry: the recently used key
/// survives, the evicted key rebuilds on its next call.
#[test]
fn a_capped_memo_evicts_its_least_recently_used_entry() {
    let mut memo = CountsMemo::new(2);
    let mut builder = CountingBuilder::default();
    memo.get_or_build(1, || builder.build(1));
    memo.get_or_build(2, || builder.build(2));
    // Touch 1: 2 becomes the least recently used.
    memo.get_or_build(1, || builder.build(1));
    // Insert 3 at the cap: 2 is evicted, 1 survives.
    memo.get_or_build(3, || builder.build(3));
    assert_eq!(memo.len(), 2, "the memo stays at its cap");
    memo.get_or_build(1, || builder.build(1));
    assert_eq!(builder.builds_for(1), 1, "the recently used key survives");
    memo.get_or_build(2, || builder.build(2));
    assert_eq!(builder.builds_for(2), 2, "the evicted key rebuilds");
}

/// Concurrent callers on one key build once: the build runs under the memo's
/// lock, so every caller after the first hits.
#[test]
fn concurrent_callers_on_one_key_build_once() {
    const CALLERS: usize = 8;
    let memo = Arc::new(Mutex::new(CountsMemo::new(4)));
    let builds = Arc::new(AtomicU64::new(0));
    let mut handles = Vec::new();
    for _ in 0..CALLERS {
        let memo = Arc::clone(&memo);
        let builds = Arc::clone(&builds);
        handles.push(std::thread::spawn(move || {
            let mut memo = memo.lock().unwrap_or_else(|error| error.into_inner());
            memo.get_or_build(7, || {
                let ticket = builds.fetch_add(1, Ordering::SeqCst) + 1;
                // Widen the race window: a memo that builds outside its lock
                // lets every caller in here.
                std::thread::yield_now();
                ticket
            })
        }));
    }
    let values: Vec<u64> = handles
        .into_iter()
        .map(|handle| handle.join().expect("a caller joins"))
        .collect();
    assert!(
        values.iter().all(|&value| value == 1),
        "every caller gets the one built value: {values:?}"
    );
    assert_eq!(
        builds.load(Ordering::SeqCst),
        1,
        "concurrent callers on one key build once"
    );
}

/// The tensor's bytes, read back through the runtime's copy path.
fn bytes_of(client: &Client, tensor: &PlainTensor) -> Vec<u8> {
    let descriptor = CopyDescriptor::new(
        tensor.binding.handle.clone(),
        [tensor.bytes()].into(),
        [1].into(),
        1,
    );
    client
        .read_tensor(vec![descriptor])
        .expect("the counts read back")[0]
        .to_vec()
}

/// The byte-identity half of the proof, on the device: the production memo's
/// reused tensor carries the same bytes `PlainTensor::of_u32s` uploads for
/// the same (batch, seq_kv), a hit reuses the held buffer, and a memo miss
/// rebuilds byte-identically. The command is the README's container
/// invocation for a device test, with this binary and test name; the memory
/// probe is started from the measurement tooling mounted read-only at
/// `/tooling`:
///
/// ```sh
/// docker run --rm \
///   --device /dev/kfd --device /dev/dri \
///   --group-add video --group-add "${WHISPER_GPU_GID}" \
///   --memory=6g --memory-swap=6g \
///   --workdir /repo/crates/colcheia-whisper \
///   -e XDG_CACHE_HOME=/cache \
///   -e LD_LIBRARY_PATH=/opt/rocm/core-7.13/lib \
///   -v "${XDG_CACHE_HOME_HOST}:/cache" \
///   -v "${WHISPER_REPO_HOST}:/repo:ro" \
///   -v "${WHISPER_TOOLING_HOST}:/tooling:ro" \
///   -v "${WHISPER_TARGET}/debug/deps:/test-bin:ro" \
///   "${WHISPER_IMAGE}" sh -c '
///     mkdir -p /cache/cubecl
///     python3 /tooling/whisper_memory_probe.py \
///       /tmp/whisper-memory.jsonl -- \
///       /test-bin/attention_counts_memo-<test-hash> \
///       hoisted_counts_are_byte_identical \
///       --exact --ignored --test-threads=1'
/// ```
///
/// The `<test-hash>` binary is produced by `cargo test --locked
/// --no-default-features --no-run --test attention_counts_memo --package
/// colcheia-whisper`; use the matching `attention_counts_memo-*` executable
/// in the target directory, as the README's device smoke test does.
#[test]
#[ignore = "requires a ROCm/HIP device and the memory-limited container invocation above"]
fn hoisted_counts_are_byte_identical() {
    let device = Device::rocm(0);
    // A small anchor tensor on the device yields the client and the cubecl
    // device through the same downcast the engine's bridge uses.
    let anchor = Tensor::<1>::zeros([1], (&device, DType::F32));
    let anchor = anchor
        .try_into_primitive::<CubeBackend>()
        .expect("the anchor is a cubecl tensor");
    let client = anchor.client.clone();
    let cube_device = anchor.device.clone();

    let batch = 2;
    let seq_kv = 1_500usize;
    let seq_kv_u32 = u32::try_from(seq_kv).expect("the extent fits u32");

    // A miss builds through of_u32s: byte-identical to a direct upload.
    let built = counts(&client, &cube_device, batch, seq_kv).expect("the counts build");
    let direct = PlainTensor::of_u32s(&client, &[batch], &vec![seq_kv_u32; batch]);
    assert_eq!(
        bytes_of(&client, &built),
        bytes_of(&client, &direct),
        "the memo's build is byte-identical to the per-call upload"
    );

    // A hit reuses the held buffer — the same allocation, no rebuild — and
    // the bytes still match the per-call upload.
    let reused = counts(&client, &cube_device, batch, seq_kv).expect("the counts hit");
    assert_eq!(
        reused.binding.handle.memory.id(),
        built.binding.handle.memory.id(),
        "a hit reuses the held buffer without a rebuild"
    );
    assert_eq!(
        bytes_of(&client, &reused),
        bytes_of(&client, &direct),
        "the reused tensor is byte-identical to the per-call upload"
    );

    // A miss on another length rebuilds byte-identically.
    let next_kv = seq_kv + 1;
    let rebuilt = counts(&client, &cube_device, batch, next_kv).expect("the counts miss rebuilds");
    let next_direct = PlainTensor::of_u32s(&client, &[batch], &vec![next_kv as u32; batch]);
    assert_eq!(
        bytes_of(&client, &rebuilt),
        bytes_of(&client, &next_direct),
        "a memo miss rebuilds byte-identically"
    );
}
