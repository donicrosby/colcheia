//! Host golden tests: the crate's three stages against the installed speech
//! boundary library, as the committed records carry it.
//!
//! Every consumed file is verified against `golden/MANIFEST.txt` (its sha256
//! and byte count) before it is read. The records are plain text or raw
//! little-endian f32 so that nothing beyond the standard library is needed.
//!
//! The generator that produced the records is
//! `scripts/generate_golden.py`; its provenance is `golden/PROVENANCE.json`.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use colcheia_speech_windowing::{
    collect_window_cuts, collect_windows, frame_count, speech_chunks, BoundaryOptions, SilenceMap,
    SpeechChunk, Window,
};

fn crate_dir() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

fn golden_dir() -> PathBuf {
    crate_dir().join("golden")
}

/// The committed manifest: relative path -> (sha256, bytes).
fn manifest() -> &'static BTreeMap<String, (String, u64)> {
    static MANIFEST: OnceLock<BTreeMap<String, (String, u64)>> = OnceLock::new();
    MANIFEST.get_or_init(|| {
        let text = fs::read_to_string(golden_dir().join("MANIFEST.txt"))
            .expect("golden/MANIFEST.txt exists");
        let mut entries = BTreeMap::new();
        for line in text.lines() {
            if line.trim().is_empty() {
                continue;
            }
            let mut fields = line.splitn(3, "  ");
            let sha = fields.next().expect("a sha256 field").to_string();
            let bytes: u64 = fields
                .next()
                .expect("a byte-count field")
                .parse()
                .expect("a byte count");
            let path = fields.next().expect("a path field").to_string();
            entries.insert(path, (sha, bytes));
        }
        entries
    })
}

/// Reads a record and asserts its sha256 and byte count against the manifest.
fn read_verified(relative: &str) -> Vec<u8> {
    let data = fs::read(golden_dir().join(relative))
        .unwrap_or_else(|error| panic!("golden/{relative} is readable: {error}"));
    let (sha, bytes) = manifest()
        .get(relative)
        .unwrap_or_else(|| panic!("golden/{relative} is in the manifest"));
    assert_eq!(
        data.len() as u64,
        *bytes,
        "golden/{relative} holds the manifest's byte count",
    );
    assert_eq!(
        sha256_hex(&data),
        *sha,
        "golden/{relative} has the manifest's sha256",
    );
    data
}

fn read_text(relative: &str) -> String {
    String::from_utf8(read_verified(relative))
        .unwrap_or_else(|_| panic!("golden/{relative} is text"))
}

fn read_f32(relative: &str) -> Vec<f32> {
    let data = read_verified(relative);
    let (chunks, remainder) = data.as_chunks::<4>();
    assert!(
        remainder.is_empty(),
        "golden/{relative} is a whole number of f32 samples",
    );
    chunks
        .iter()
        .map(|bytes| f32::from_bits(u32::from_le_bytes(*bytes)))
        .collect()
}

fn parse_f64(token: &str) -> f64 {
    token
        .parse()
        .unwrap_or_else(|error| panic!("{token:?} is a float: {error}"))
}

fn parse_usize(token: &str) -> usize {
    token
        .parse()
        .unwrap_or_else(|error| panic!("{token:?} is an integer: {error}"))
}

/// One input's record from `golden/inputs.txt`.
struct InputSpec {
    name: String,
    samples: usize,
    frames: usize,
    sampling_rate: usize,
    options: BoundaryOptions,
}

fn load_inputs() -> Vec<InputSpec> {
    let mut inputs = Vec::new();
    for line in read_text("inputs.txt").lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let tokens: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(tokens[0], "input", "the input records start with `input`");
        let name = tokens[1].to_string();
        let mut fields: BTreeMap<&str, &str> = BTreeMap::new();
        for pair in tokens[2..].chunks(2) {
            assert_eq!(pair.len(), 2, "the input record is key/value pairs");
            fields.insert(pair[0], pair[1]);
        }
        let options = BoundaryOptions {
            threshold: parse_f64(fields["threshold"]),
            neg_threshold: match fields["neg_threshold"] {
                "auto" => None,
                value => Some(parse_f64(value)),
            },
            min_speech_duration_ms: parse_usize(fields["min_speech_ms"]) as u32,
            max_speech_duration_s: parse_f64(fields["max_speech_s"]),
            min_silence_duration_ms: parse_usize(fields["min_silence_ms"]) as u32,
            speech_pad_ms: parse_usize(fields["pad_ms"]) as u32,
        };
        let samples = parse_usize(fields["samples"]);
        let frames = parse_usize(fields["frames"]);
        let sampling_rate = parse_usize(fields["sampling_rate"]);
        assert_eq!(
            frame_count(samples),
            frames,
            "the record's frame count is the padded frame count of its samples",
        );
        inputs.push(InputSpec {
            name,
            samples,
            frames,
            sampling_rate,
            options,
        });
    }
    assert!(!inputs.is_empty(), "the input registry is not empty");
    inputs
}

fn load_chunks(relative: &str) -> Vec<SpeechChunk> {
    let mut chunks = Vec::new();
    for line in read_text(relative).lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let tokens: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(tokens.len(), 2, "a chunk line is two sample indices");
        chunks.push(SpeechChunk {
            start: parse_usize(tokens[0]),
            end: parse_usize(tokens[1]),
        });
    }
    chunks
}

fn load_windows(relative: &str) -> Vec<Window> {
    let mut windows = Vec::new();
    for line in read_text(relative).lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let tokens: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(tokens.len(), 4, "a window line is four fields");
        let segments = if tokens[3] == "-" {
            Vec::new()
        } else {
            tokens[3]
                .split(',')
                .map(|segment| {
                    let (start, end) = segment.split_once(':').expect("start:end");
                    SpeechChunk {
                        start: parse_usize(start),
                        end: parse_usize(end),
                    }
                })
                .collect()
        };
        windows.push(Window {
            audio_length_samples: parse_usize(tokens[0]),
            offset_seconds: parse_f64(tokens[1]),
            duration_seconds: parse_f64(tokens[2]),
            segments,
        });
    }
    windows
}

/// The crate's machine on each committed probability dump, against the
/// installed library's chunk list, sample for sample.
#[test]
fn chunks_match_installed_library() {
    let inputs = load_inputs();
    for input in &inputs {
        let probabilities = read_f32(&format!("probabilities/{}.f32", input.name));
        assert_eq!(
            probabilities.len(),
            input.frames,
            "{}: the dump holds one probability per padded frame",
            input.name,
        );
        let waveform = read_verified(&format!("inputs/{}.f32", input.name));
        assert_eq!(
            waveform.len() / 4,
            input.samples,
            "{}: the committed waveform holds the record's samples",
            input.name,
        );
        let expected = load_chunks(&format!("chunks/{}.txt", input.name));
        let computed = speech_chunks(
            &probabilities,
            input.samples,
            input.sampling_rate,
            &input.options,
        )
        .expect("committed golden inputs are valid");
        assert_eq!(
            computed, expected,
            "{}: the machine reproduces the installed library's chunks",
            input.name,
        );
    }
    assert!(inputs.len() >= 8, "every named input has a record");
}

/// The crate's collector on each committed chunk list, at the default
/// thirty-second maximum and at a ten-second maximum.
#[test]
fn windows_match_installed_library() {
    for input in &load_inputs() {
        let chunks = load_chunks(&format!("chunks/{}.txt", input.name));
        for (maximum, suffix) in [(30.0, "max30"), (10.0, "max10")] {
            let expected = load_windows(&format!("windows/{}__{}.txt", input.name, suffix));
            let computed = collect_windows(&chunks, input.sampling_rate, maximum)
                .expect("committed golden inputs are valid");
            assert_eq!(
                computed, expected,
                "{}: the collector reproduces the installed library's windows at the {} s maximum",
                input.name, maximum,
            );
        }
    }
}

/// The cut behind every committed window record: the same input's chunk list,
/// the maximum the record's name carries, and the record's own window lines.
///
/// Each window's chunk lengths sum to its recorded `audio_length_samples`, and
/// the recorded segments are the window's chunks with the first removed for
/// every window after the first and unaltered for the first — the library
/// carries the chunk that opened a window but never lists it in that window's
/// segments (`vad.py:225-233`).
#[test]
fn window_cuts_match_committed_records() {
    let mut names: Vec<String> = std::fs::read_dir(golden_dir().join("windows"))
        .expect("golden/windows exists")
        .map(|entry| {
            entry
                .expect("a windows entry")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    names.sort();
    assert_eq!(names.len(), 16, "the 16 committed window records");

    let inputs = load_inputs();
    for name in &names {
        let stem = name.strip_suffix(".txt").expect("records are .txt");
        let (input_name, maximum) = stem
            .rsplit_once("__max")
            .expect("a record name carries its maximum");
        let maximum: f64 = maximum.parse().expect("the maximum is a number");
        let input = inputs
            .iter()
            .find(|input| input.name == input_name)
            .unwrap_or_else(|| panic!("{name}: the record names a committed input"));
        let chunks = load_chunks(&format!("chunks/{}.txt", input.name));
        let records = load_windows(&format!("windows/{name}"));
        let cuts = collect_window_cuts(&chunks, input.sampling_rate, maximum)
            .expect("committed golden inputs are valid");

        assert_eq!(
            cuts.len(),
            records.len(),
            "{name}: one cut per recorded window"
        );
        for (index, (cut, record)) in cuts.iter().zip(&records).enumerate() {
            let samples: usize = cut.iter().map(|chunk| chunk.end - chunk.start).sum();
            assert_eq!(
                samples, record.audio_length_samples,
                "{name}: window {index}'s cut sums to its audio length"
            );
            let expected: Vec<SpeechChunk> = if index == 0 {
                cut.clone()
            } else {
                cut.iter().skip(1).copied().collect()
            };
            assert_eq!(
                expected, record.segments,
                "{name}: window {index}'s listed segments are its cut with the first removed"
            );
        }
    }
}

/// The no-speech input yields one empty window with zero offset, duration and
/// segments, at both maxima.
#[test]
fn no_speech_input_yields_one_empty_window() {
    let chunks = load_chunks("chunks/no-speech.txt");
    assert!(chunks.is_empty(), "the no-speech input has no chunks");
    for suffix in ["max30", "max10"] {
        let windows = load_windows(&format!("windows/no-speech__{suffix}.txt"));
        assert_eq!(
            windows,
            vec![Window {
                audio_length_samples: 0,
                offset_seconds: 0.0,
                duration_seconds: 0.0,
                segments: Vec::new(),
            }],
            "the no-speech input yields one empty window ({suffix})",
        );
    }
}

/// The crate's silence map on each committed chunk list, against the installed
/// library's restored times, the boundary-exact end included.
#[test]
fn restored_times_match_installed_library() {
    let mut checked = 0;
    for input in &load_inputs() {
        let relative = format!("restored/{}.txt", input.name);
        if !golden_dir().join(&relative).exists() {
            continue;
        }
        let chunks = load_chunks(&format!("chunks/{}.txt", input.name));
        let map = SilenceMap::new(&chunks, input.sampling_rate)
            .expect("committed golden inputs are valid");
        for line in read_text(&relative).lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let tokens: Vec<&str> = line.split_whitespace().collect();
            assert_eq!(tokens.len(), 4, "a restored line is four times");
            let start_in = parse_f64(tokens[0]);
            let end_in = parse_f64(tokens[1]);
            let start_out = parse_f64(tokens[2]);
            let end_out = parse_f64(tokens[3]);
            assert_eq!(
                map.original_time(start_in, None, false),
                start_out,
                "{}: the restored start of {start_in}",
                input.name,
            );
            assert_eq!(
                map.original_time(end_in, None, true),
                end_out,
                "{}: the restored end of {end_in}",
                input.name,
            );
            checked += 1;
        }
    }
    assert!(
        checked > 8,
        "the restored records carry the constructed segments"
    );
}

/// The installed machine's own output on the hand-computed rule sequences,
/// run through a stub probability source (the records were generated by the
/// installed frame loop, not by this crate).
#[test]
fn rule_sequences_match_installed_library() {
    let directory = golden_dir().join("sequences");
    let mut names: Vec<String> = fs::read_dir(&directory)
        .expect("golden/sequences exists")
        .map(|entry| {
            entry
                .expect("a directory entry")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .filter(|name| name.ends_with(".txt"))
        .collect();
    names.sort();
    assert!(names.len() >= 15, "every rule sequence has a record");
    for name in names {
        let text = read_text(&format!("sequences/{name}"));
        let mut lines = text.lines().filter(|line| !line.trim().is_empty());
        let header: Vec<&str> = lines
            .next()
            .expect("a header line")
            .split_whitespace()
            .collect();
        let mut fields: BTreeMap<&str, &str> = BTreeMap::new();
        for pair in header.chunks(2) {
            fields.insert(pair[0], pair[1]);
        }
        let samples = parse_usize(fields["samples"]);
        let frames = parse_usize(fields["frames"]);
        let probabilities = read_f32(fields["probs"]);
        assert_eq!(
            probabilities.len(),
            frames,
            "{name}: the dump's frame count"
        );
        assert_eq!(
            frame_count(samples),
            frames,
            "{name}: the padded frame count"
        );

        let options_line: Vec<&str> = lines
            .next()
            .expect("an options line")
            .split_whitespace()
            .collect();
        assert_eq!(options_line[0], "options");
        let mut values: BTreeMap<&str, &str> = BTreeMap::new();
        for pair in options_line[1..].chunks(2) {
            values.insert(pair[0], pair[1]);
        }
        let options = BoundaryOptions {
            threshold: parse_f64(values["threshold"]),
            neg_threshold: match values["neg_threshold"] {
                "auto" => None,
                value => Some(parse_f64(value)),
            },
            min_speech_duration_ms: parse_usize(values["min_speech_ms"]) as u32,
            max_speech_duration_s: parse_f64(values["max_speech_s"]),
            min_silence_duration_ms: parse_usize(values["min_silence_ms"]) as u32,
            speech_pad_ms: parse_usize(values["pad_ms"]) as u32,
        };
        let sampling_rate = parse_usize(values["sampling_rate"]);

        let mut expected = Vec::new();
        for line in lines {
            let tokens: Vec<&str> = line.split_whitespace().collect();
            assert_eq!(tokens[0], "chunk", "{name}: a chunk line");
            expected.push(SpeechChunk {
                start: parse_usize(tokens[1]),
                end: parse_usize(tokens[2]),
            });
        }
        let computed = speech_chunks(&probabilities, samples, sampling_rate, &options)
            .expect("committed golden inputs are valid");
        assert_eq!(
            computed, expected,
            "{name}: the machine reproduces the installed machine's chunks",
        );
    }
}

/// The crate names no model and depends on no `colcheia-` crate.
#[test]
fn source_names_no_model() {
    // The needles are assembled from parts so that this scan's own source
    // names no model either.
    let needles = [
        ["whi", "sper"].concat(),
        ["sil", "ero"].concat(),
        ["kok", "oro"].concat(),
        ["libri", "speech"].concat(),
    ];
    let mut scanned = 0;
    scan_tree(&crate_dir().join("src"), &needles, &mut scanned);
    scan_tree(&crate_dir().join("tests"), &needles, &mut scanned);
    scan_tree(&crate_dir().join("scripts"), &needles, &mut scanned);
    let manifest = fs::read_to_string(crate_dir().join("Cargo.toml")).expect("Cargo.toml");
    for needle in &needles {
        assert!(
            !manifest.to_ascii_lowercase().contains(needle),
            "Cargo.toml names no model ({needle:?} absent)",
        );
    }

    let dependency_tables = ["dependencies", "dev-dependencies", "build-dependencies"];
    let mut in_dependency_table = false;
    for line in manifest.lines().map(str::trim) {
        if let Some(table) = line
            .strip_prefix('[')
            .and_then(|line| line.strip_suffix(']'))
        {
            in_dependency_table = dependency_tables
                .iter()
                .any(|name| table == *name || table.ends_with(&format!(".{name}")));

            let subtable_dependency = dependency_tables.iter().find_map(|name| {
                table.strip_prefix(&format!("{name}.")).or_else(|| {
                    table
                        .rsplit_once(&format!(".{name}."))
                        .map(|(_, dependency)| dependency)
                })
            });
            if let Some(dependency) = subtable_dependency {
                let dependency = dependency.trim_matches('"').trim_matches('\'');
                assert!(
                    !dependency.starts_with("colcheia-"),
                    "the crate depends on no colcheia crate ({dependency:?} absent)",
                );
            }
            continue;
        }

        if in_dependency_table {
            if let Some((dependency, _)) = line.split_once('=') {
                let dependency = dependency.trim().trim_matches('"').trim_matches('\'');
                assert!(
                    !dependency.starts_with("colcheia-"),
                    "the crate depends on no colcheia crate ({dependency:?} absent)",
                );
            }
        }
    }
    assert!(scanned >= 6, "the scan read the crate's files");
}

fn scan_tree(directory: &Path, needles: &[String], scanned: &mut usize) {
    let entries = match fs::read_dir(directory) {
        Ok(entries) => entries,
        Err(error) => panic!("{} is readable: {error}", directory.display()),
    };
    for entry in entries {
        let path = entry.expect("a directory entry").path();
        if path.is_dir() {
            if path.file_name().is_some_and(|name| name == "target") {
                continue;
            }
            scan_tree(&path, needles, scanned);
            continue;
        }
        let data = match fs::read(&path) {
            Ok(data) => data,
            Err(_) => continue,
        };
        let text = match String::from_utf8(data) {
            Ok(text) => text.to_ascii_lowercase(),
            Err(_) => continue,
        };
        *scanned += 1;
        for needle in needles {
            assert!(
                !text.contains(needle),
                "{} names no model ({needle:?} absent)",
                path.display(),
            );
        }
    }
}

/// SHA-256 known answers: the scan's hash must be the real one.
#[test]
fn sha256_matches_known_digests() {
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
    );
}

/// Every file under `golden/` is in the manifest with its byte count and
/// sha256, and the manifest lists nothing that is missing.
#[test]
fn manifest_covers_every_committed_record() {
    let mut present: Vec<String> = Vec::new();
    walk_golden(&golden_dir(), &mut present);
    present.sort();
    assert!(
        !present.is_empty(),
        "the golden directory holds its records"
    );
    for relative in &present {
        let data = fs::read(golden_dir().join(relative)).expect("the record is readable");
        let (sha, bytes) = manifest()
            .get(relative)
            .unwrap_or_else(|| panic!("golden/{relative} is in the manifest"));
        assert_eq!(
            data.len() as u64,
            *bytes,
            "golden/{relative}: manifest bytes"
        );
        assert_eq!(
            sha256_hex(&data),
            *sha,
            "golden/{relative}: manifest sha256"
        );
    }
    for relative in manifest().keys() {
        assert!(
            present.contains(relative),
            "the manifest's {relative} exists on disk",
        );
    }
}

fn walk_golden(directory: &Path, out: &mut Vec<String>) {
    for entry in fs::read_dir(directory).expect("the golden directory is readable") {
        let path = entry.expect("a directory entry").path();
        if path.is_dir() {
            walk_golden(&path, out);
            continue;
        }
        let relative = path
            .strip_prefix(golden_dir())
            .expect("a path under golden")
            .to_string_lossy()
            .into_owned();
        if relative == "MANIFEST.txt" {
            continue;
        }
        out.push(relative);
    }
}

/// The crate's own SHA-256, small enough to keep the tests standard-library
/// only; `sha256_matches_known_digests` proves it.
fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];
    let mut state: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];
    let mut message = data.to_vec();
    message.push(0x80);
    while message.len() % 64 != 56 {
        message.push(0);
    }
    message.extend_from_slice(&((data.len() as u64) * 8).to_be_bytes());
    let (blocks, remainder) = message.as_chunks::<64>();
    assert!(remainder.is_empty(), "the padded message is whole blocks");
    for block in blocks {
        let mut words = [0u32; 64];
        for (index, word) in words.iter_mut().take(16).enumerate() {
            *word = u32::from_be_bytes([
                block[4 * index],
                block[4 * index + 1],
                block[4 * index + 2],
                block[4 * index + 3],
            ]);
        }
        for index in 16..64 {
            let s0 = words[index - 15].rotate_right(7)
                ^ words[index - 15].rotate_right(18)
                ^ (words[index - 15] >> 3);
            let s1 = words[index - 2].rotate_right(17)
                ^ words[index - 2].rotate_right(19)
                ^ (words[index - 2] >> 10);
            words[index] = words[index - 16]
                .wrapping_add(s0)
                .wrapping_add(words[index - 7])
                .wrapping_add(s1);
        }
        let mut a = state[0];
        let mut b = state[1];
        let mut c = state[2];
        let mut d = state[3];
        let mut e = state[4];
        let mut f = state[5];
        let mut g = state[6];
        let mut h = state[7];
        for index in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let choose = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(choose)
                .wrapping_add(K[index])
                .wrapping_add(words[index]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let majority = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(majority);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }
    state.iter().map(|word| format!("{word:08x}")).collect()
}
