//! The safetensors header and payload readers.
//!
//! The header is an 8-byte little-endian length followed by a JSON object
//! naming each tensor's dtype, shape and data offsets. Reading it moves no
//! tensor data, which is what lets the key proof run before any payload is
//! read.

use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom};

use crate::error::ParseFailure;

use serde::Deserialize;

/// The largest header this reader accepts; a larger one is refused rather
/// than allocated.
const MAX_HEADER_BYTES: u64 = 64 * 1024 * 1024;

/// One tensor's entry in the header.
#[derive(Clone, Debug, Deserialize)]
pub(crate) struct Entry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

impl Entry {
    /// The dtype the file declares for this tensor.
    pub(crate) fn dtype(&self) -> &str {
        &self.dtype
    }

    /// The shape the file declares for this tensor.
    pub(crate) fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// The tensor's byte range in the file's data section.
    pub(crate) fn data_offsets(&self) -> [usize; 2] {
        self.data_offsets
    }
}

/// A parsed safetensors header.
#[derive(Clone, Debug)]
pub(crate) struct Header {
    entries: BTreeMap<String, Entry>,
    data_start: u64,
}

impl Header {
    /// The file's tensor entries, keyed by name.
    pub(crate) fn entries(&self) -> &BTreeMap<String, Entry> {
        &self.entries
    }
}

/// Read a safetensors header from the start of `reader`.
///
/// Only the 8-byte length and the header bytes are read.
///
/// # Errors
///
/// Returns a message when the length cannot be read, the header is too large,
/// the header is not a JSON object of tensor entries, or an entry's offsets
/// run backwards.
pub(crate) fn read_header<R: Read + Seek>(reader: &mut R) -> Result<Header, ParseFailure> {
    reader
        .seek(SeekFrom::Start(0))
        .map_err(|error| ParseFailure::Io { kind: error.kind() })?;
    let mut length_bytes = [0u8; 8];
    reader
        .read_exact(&mut length_bytes)
        .map_err(|error| ParseFailure::Io { kind: error.kind() })?;
    let header_length = u64::from_le_bytes(length_bytes);
    if header_length > MAX_HEADER_BYTES {
        return Err(ParseFailure::Header);
    }
    let header_length = usize::try_from(header_length)
        .map_err(|_| ParseFailure::Offset)?;
    let mut buffer = vec![0u8; header_length];
    reader
        .read_exact(&mut buffer)
        .map_err(|error| ParseFailure::Io { kind: error.kind() })?;
    let value: serde_json::Value = serde_json::from_slice(&buffer)
        .map_err(|_| ParseFailure::Header)?;
    let object = value
        .as_object()
        .ok_or(ParseFailure::Header)?;
    let mut entries = BTreeMap::new();
    for (name, entry) in object {
        if name == "__metadata__" {
            continue;
        }
        let entry: Entry = serde_json::from_value(entry.clone())
            .map_err(|_| ParseFailure::TensorInfo)?;
        if entry.data_offsets[0] > entry.data_offsets[1] {
            return Err(ParseFailure::Offset);
        }
        entries.insert(name.clone(), entry);
    }
    Ok(Header {
        entries,
        data_start: 8 + header_length as u64,
    })
}

/// Read one tensor's payload bytes.
///
/// # Errors
///
/// Returns a message when the tensor is not in the header or its payload
/// cannot be read.
pub(crate) fn read_payload<R: Read + Seek>(
    reader: &mut R,
    header: &Header,
    name: &str,
) -> Result<Vec<u8>, ParseFailure> {
    let entry = header
        .entries()
        .get(name)
        .ok_or(ParseFailure::TensorInfo)?;
    let [start, end] = entry.data_offsets();
    let length = end
        .checked_sub(start)
        .ok_or(ParseFailure::Offset)?;
    let offset = header
        .data_start
        .checked_add(start as u64)
        .ok_or(ParseFailure::Offset)?;
    reader
        .seek(SeekFrom::Start(offset))
        .map_err(|error| ParseFailure::Io { kind: error.kind() })?;
    let mut bytes = vec![0u8; length];
    reader
        .read_exact(&mut bytes)
        .map_err(|error| ParseFailure::Io { kind: error.kind() })?;
    Ok(bytes)
}
