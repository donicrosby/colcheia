//! A standard-library ONNX protobuf reader: the graph's initializers, metadata
//! first and payloads only after the key proof.
//!
//! The reader walks the protobuf wire format directly: `ModelProto.graph`
//! (field 7), `GraphProto.initializer` (field 5) and each `TensorProto`'s
//! name, dtype, dims and data fields. The header pass skips every payload, so
//! the key proof runs on names, dtypes and shapes alone.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{Read, Seek, SeekFrom};

use crate::error::{LoadParseError, ParseFailure};

/// One initializer as the graph declares it.
#[derive(Clone, Debug)]
pub(crate) struct Initializer {
    /// The initializer's name.
    pub(crate) name: String,
    /// The ONNX `data_type` code.
    pub(crate) data_type: i64,
    /// The initializer's dimensions.
    pub(crate) dims: Vec<usize>,
    /// The absolute offset and byte length of `raw_data`, when the graph
    /// stores the payload there.
    pub(crate) raw_data: Option<(u64, usize)>,
    /// `float_data`, decoded only when payloads are being read.
    pub(crate) float_data: Option<Vec<f32>>,
}

/// The graph's initializer headers.
#[derive(Clone, Debug)]
pub(crate) struct Header {
    /// Every initializer the graph declares, in graph order.
    pub(crate) initializers: Vec<Initializer>,
}

/// Scan an ONNX model header without loading initializer payloads.
///
/// # Errors
///
/// Returns [`LoadParseError`] when the model is not well-formed protobuf, its
/// graph is absent, or an initializer's metadata is unusable.
pub(crate) fn read_header<R: Read + Seek>(reader: &mut R) -> Result<Header, LoadParseError> {
    Ok(Header {
        initializers: scan(reader, Capture::HeaderOnly)?,
    })
}

/// Read the payloads for the requested initializer names.
///
/// # Errors
///
/// Returns [`LoadParseError`] when the graph cannot be scanned, a requested
/// initializer is absent, or a packed payload's width is not a multiple of
/// four.
pub(crate) fn read_payloads<R: Read + Seek>(
    reader: &mut R,
    names: &BTreeSet<String>,
) -> Result<BTreeMap<String, Vec<u8>>, LoadParseError> {
    let initializers = scan(reader, Capture::Payloads)?;
    let mut payloads = BTreeMap::new();
    for name in names {
        let initializer = initializers
            .iter()
            .find(|initializer| &initializer.name == name)
            .ok_or(LoadParseError::Malformed(ParseFailure::TensorInfo))?;
        let bytes = match (&initializer.raw_data, &initializer.float_data) {
            (Some((offset, length)), _) => {
                reader
                    .seek(SeekFrom::Start(*offset))
                    .map_err(|error| LoadParseError::Malformed(ParseFailure::Io(error.kind())))?;
                let mut bytes = vec![0u8; *length];
                reader
                    .read_exact(&mut bytes)
                    .map_err(|error| LoadParseError::Malformed(ParseFailure::Io(error.kind())))?;
                bytes
            }
            (None, Some(values)) => values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect(),
            (None, None) => {
                return Err(LoadParseError::Malformed(ParseFailure::TensorInfo));
            }
        };
        payloads.insert(name.clone(), bytes);
    }
    Ok(payloads)
}

/// A reader bounded to one length-delimited protobuf message.
struct Bounded<'a, R> {
    reader: &'a mut R,
    remaining: u64,
}

/// Whether the scan decodes payloads or skips them.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Capture {
    /// Metadata only: every payload is skipped.
    HeaderOnly,
    /// Payloads are decoded so a later read can return them.
    Payloads,
}

impl<R: Read + Seek> Bounded<'_, R> {
    /// Read one byte within the current protobuf message.
    fn read_byte(&mut self) -> Result<u8, LoadParseError> {
        let mut byte = [0u8; 1];
        self.read_exact(&mut byte)?;
        Ok(byte[0])
    }

    /// Read the bounded ONNX protobuf's next varint.
    fn read_varint(&mut self) -> Result<u64, LoadParseError> {
        let mut value = 0u64;
        for shift in (0..70).step_by(7) {
            let byte = self.read_byte()?;
            if shift == 63 && byte > 1 {
                return Err(LoadParseError::Malformed(ParseFailure::Offset));
            }
            value |= u64::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                return Ok(value);
            }
        }
        Err(LoadParseError::Malformed(ParseFailure::Offset))
    }

    /// Read exactly this field's bytes without crossing its message boundary.
    fn read_exact(&mut self, buffer: &mut [u8]) -> Result<(), LoadParseError> {
        let length = u64::try_from(buffer.len())
            .map_err(|_| LoadParseError::Malformed(ParseFailure::Offset))?;
        if length > self.remaining {
            return Err(LoadParseError::Malformed(ParseFailure::Offset));
        }
        self.reader
            .read_exact(buffer)
            .map_err(|error| LoadParseError::Malformed(ParseFailure::Io(error.kind())))?;
        self.remaining -= length;
        Ok(())
    }

    /// Skip this many bytes within the current message.
    fn skip(&mut self, length: u64) -> Result<(), LoadParseError> {
        if length > self.remaining {
            return Err(LoadParseError::Malformed(ParseFailure::Offset));
        }
        let skip =
            i64::try_from(length).map_err(|_| LoadParseError::Malformed(ParseFailure::Offset))?;
        self.reader
            .seek(SeekFrom::Current(skip))
            .map_err(|error| LoadParseError::Malformed(ParseFailure::Io(error.kind())))?;
        self.remaining -= length;
        Ok(())
    }

    /// Return the current reader position.
    fn position(&mut self) -> Result<u64, LoadParseError> {
        self.reader
            .stream_position()
            .map_err(|error| LoadParseError::Malformed(ParseFailure::Io(error.kind())))
    }

    /// Enter a nested length-delimited protobuf message.
    fn enter(&mut self, length: u64) -> Result<Bounded<'_, R>, LoadParseError> {
        if length > self.remaining {
            return Err(LoadParseError::Malformed(ParseFailure::Offset));
        }
        let reader = &mut *self.reader;
        self.remaining -= length;
        Ok(Bounded {
            reader,
            remaining: length,
        })
    }

    /// Ensure no bytes remain in the current message.
    fn finish(&mut self) -> Result<(), LoadParseError> {
        if self.remaining == 0 {
            Ok(())
        } else {
            Err(LoadParseError::Malformed(ParseFailure::Offset))
        }
    }

    /// Read a protobuf field key.
    fn field(&mut self) -> Result<Option<(u64, u32)>, LoadParseError> {
        if self.remaining == 0 {
            return Ok(None);
        }
        let key = self.read_varint()?;
        let field = key >> 3;
        let wire = (key & 0x07) as u32;
        if field == 0 {
            return Err(LoadParseError::Malformed(ParseFailure::Header));
        }
        Ok(Some((field, wire)))
    }

    /// Skip a field using its protobuf wire type.
    fn skip_field(&mut self, wire: u32) -> Result<(), LoadParseError> {
        match wire {
            0 => {
                self.read_varint()?;
                Ok(())
            }
            1 => self.skip(8),
            2 => {
                let length = self.read_varint()?;
                self.skip(length)
            }
            5 => self.skip(4),
            _ => Err(LoadParseError::Malformed(ParseFailure::Header)),
        }
    }
}

/// Scan an ONNX model and collect its tensor initializers.
fn scan<R: Read + Seek>(
    reader: &mut R,
    capture: Capture,
) -> Result<Vec<Initializer>, LoadParseError> {
    reader
        .seek(SeekFrom::Start(0))
        .map_err(|error| LoadParseError::Malformed(ParseFailure::Io(error.kind())))?;
    let file_length = reader
        .seek(SeekFrom::End(0))
        .map_err(|error| LoadParseError::Malformed(ParseFailure::Io(error.kind())))?;
    reader
        .seek(SeekFrom::Start(0))
        .map_err(|error| LoadParseError::Malformed(ParseFailure::Io(error.kind())))?;
    let mut model = Bounded {
        reader,
        remaining: file_length,
    };
    let mut initializers = Vec::new();
    let mut has_graph = false;
    while let Some((field, wire)) = model.field()? {
        if field == 7 && wire == 2 {
            let length = model.read_varint()?;
            let mut graph = model.enter(length)?;
            initializers.extend(scan_graph(&mut graph, capture)?);
            graph.finish()?;
            has_graph = true;
        } else {
            model.skip_field(wire)?;
        }
    }
    if !has_graph {
        return Err(LoadParseError::Malformed(ParseFailure::Header));
    }
    Ok(initializers)
}

/// Scan a graph message and collect its tensor initializers.
fn scan_graph<R: Read + Seek>(
    graph: &mut Bounded<'_, R>,
    capture: Capture,
) -> Result<Vec<Initializer>, LoadParseError> {
    let mut initializers = Vec::new();
    while let Some((field, wire)) = graph.field()? {
        if field == 5 && wire == 2 {
            let length = graph.read_varint()?;
            let mut tensor = graph.enter(length)?;
            initializers.push(scan_tensor(&mut tensor, capture)?);
            tensor.finish()?;
        } else {
            graph.skip_field(wire)?;
        }
    }
    Ok(initializers)
}

/// Scan a TensorProto initializer's metadata and, when requested, payload.
fn scan_tensor<R: Read + Seek>(
    tensor: &mut Bounded<'_, R>,
    capture: Capture,
) -> Result<Initializer, LoadParseError> {
    let mut dims = Vec::new();
    let mut data_type = None;
    let mut name = None;
    let mut raw_data = None;
    let mut float_data = None;
    while let Some((field, wire)) = tensor.field()? {
        match (field, wire) {
            (1, 0) => dims.push(usize_from(tensor.read_varint()?)?),
            (1, 2) => {
                let length = tensor.read_varint()?;
                let mut packed = tensor.enter(length)?;
                while let Some((field, wire)) = packed.field()? {
                    if field != 1 || wire != 0 {
                        return Err(LoadParseError::Malformed(ParseFailure::TensorInfo));
                    }
                    dims.push(usize_from(packed.read_varint()?)?);
                }
            }
            (2, 0) => {
                let code = tensor.read_varint()?;
                data_type = Some(i64::try_from(code).map_err(|_| ParseFailure::TensorInfo)?);
            }
            (8, 2) => {
                let length = tensor.read_varint()?;
                let length = usize_from(length)?;
                let mut bytes = vec![0u8; length];
                tensor.read_exact(&mut bytes)?;
                name = Some(String::from_utf8(bytes).map_err(|_| ParseFailure::TensorInfo)?);
            }
            (9, 2) => {
                let length = tensor.read_varint()?;
                let offset = tensor.position()?;
                let length = usize_from(length)?;
                raw_data = Some((offset, length));
                tensor.skip(length as u64)?;
            }
            (4, 5) => {
                let mut bytes = [0u8; 4];
                tensor.read_exact(&mut bytes)?;
                if capture == Capture::Payloads {
                    float_data
                        .get_or_insert_with(Vec::new)
                        .push(f32::from_le_bytes(bytes));
                }
            }
            (4, 2) if capture == Capture::Payloads => {
                let length = tensor.read_varint()?;
                let length = usize_from(length)?;
                let mut bytes = vec![0u8; length];
                tensor.read_exact(&mut bytes)?;
                float_data = Some(decode_packed_floats(&bytes)?);
            }
            _ => tensor.skip_field(wire)?,
        }
    }
    let data_type = data_type.ok_or(LoadParseError::Malformed(ParseFailure::TensorInfo))?;
    let name = name.ok_or(LoadParseError::Malformed(ParseFailure::TensorInfo))?;
    Ok(Initializer {
        name,
        data_type,
        dims,
        raw_data,
        float_data,
    })
}

/// Convert an ONNX length or dimension to the host index type.
fn usize_from(value: u64) -> Result<usize, LoadParseError> {
    usize::try_from(value).map_err(|_| LoadParseError::Malformed(ParseFailure::Offset))
}

/// Decode a packed little-endian float32 payload.
///
/// A width that is not a multiple of four is refused with
/// [`LoadParseError::PackedFloatWidth`] before the chunk split runs, so the
/// residual debug assertion in the split guards the check itself and no input
/// reaches it.
fn decode_packed_floats(bytes: &[u8]) -> Result<Vec<f32>, LoadParseError> {
    let (chunks, remainder) = bytes.as_chunks::<4>();
    if !remainder.is_empty() {
        return Err(LoadParseError::PackedFloatWidth { bytes: bytes.len() });
    }
    debug_assert!(remainder.is_empty());
    Ok(chunks
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect())
}
