//! A standard-library ONNX protobuf reader: the graph's initializers, metadata
//! first and payloads only after the key proof.
//!
//! The reader walks the protobuf wire format directly: `ModelProto.graph`
//! (field 7), `GraphProto.initializer` (field 5) and each `TensorProto`'s
//! name, dtype, dims and data fields. The header pass skips every payload, so
//! the key proof runs on names, dtypes and shapes alone.

use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom};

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

/// Read the graph's initializer headers, skipping every payload.
///
/// # Errors
///
/// Returns a message when the file is not a well-formed model or its graph
/// carries an unusable initializer.
pub(crate) fn read_header<R: Read + Seek>(reader: &mut R) -> Result<Header, String> {
    let initializers = scan(reader, Capture::HeaderOnly)?;
    Ok(Header { initializers })
}

/// Read the named initializers' payloads as raw little-endian bytes.
///
/// # Errors
///
/// Returns a message when the graph cannot be scanned, a requested
/// initializer is absent, or its payload cannot be read.
pub(crate) fn read_payloads<R: Read + Seek>(
    reader: &mut R,
    names: &std::collections::BTreeSet<String>,
) -> Result<BTreeMap<String, Vec<u8>>, String> {
    let initializers = scan(reader, Capture::Payloads)?;
    let mut payloads = BTreeMap::new();
    for initializer in initializers {
        if !names.contains(&initializer.name) {
            continue;
        }
        let bytes = if let Some((offset, length)) = initializer.raw_data {
            reader
                .seek(SeekFrom::Start(offset))
                .map_err(|error| format!("seek to {}'s raw_data: {error}", initializer.name))?;
            let mut bytes = vec![0u8; length];
            reader
                .read_exact(&mut bytes)
                .map_err(|error| format!("read {}'s raw_data: {error}", initializer.name))?;
            bytes
        } else if let Some(values) = initializer.float_data {
            values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect()
        } else {
            return Err(format!(
                "the initializer {} holds neither raw_data nor float_data",
                initializer.name
            ));
        };
        payloads.insert(initializer.name, bytes);
    }
    Ok(payloads)
}

/// Whether the scan decodes payloads or skips them.
#[derive(Clone, Copy)]
enum Capture {
    /// Metadata only: every payload is skipped.
    HeaderOnly,
    /// Payloads are decoded so a later read can return them.
    Payloads,
}

/// A reader bounded to one length-delimited protobuf message.
struct Bounded<'a, R> {
    reader: &'a mut R,
    remaining: u64,
}

impl<R: Read + Seek> Bounded<'_, R> {
    fn read_varint(&mut self) -> Result<u64, String> {
        let mut value = 0u64;
        let mut shift = 0u32;
        loop {
            if shift >= 64 {
                return Err("a varint wider than 64 bits".to_owned());
            }
            let mut byte = [0u8; 1];
            self.read_exact(&mut byte)?;
            let byte = byte[0];
            value |= u64::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                return Ok(value);
            }
            shift += 7;
        }
    }

    fn read_exact(&mut self, buffer: &mut [u8]) -> Result<(), String> {
        let length = buffer.len() as u64;
        if length > self.remaining {
            return Err("a field runs past its message boundary".to_owned());
        }
        self.reader
            .read_exact(buffer)
            .map_err(|error| format!("read {} bytes: {error}", buffer.len()))?;
        self.remaining -= length;
        Ok(())
    }

    fn skip(&mut self, length: u64) -> Result<(), String> {
        if length > self.remaining {
            return Err("a field runs past its message boundary".to_owned());
        }
        self.reader
            .seek(SeekFrom::Current(length as i64))
            .map_err(|error| format!("skip {length} bytes: {error}"))?;
        self.remaining -= length;
        Ok(())
    }

    fn position(&mut self) -> Result<u64, String> {
        self.reader
            .stream_position()
            .map_err(|error| format!("read the stream position: {error}"))
    }

    fn enter(&mut self, length: u64) -> Result<Bounded<'_, R>, String> {
        if length > self.remaining {
            return Err("a sub-message runs past its parent".to_owned());
        }
        self.remaining -= length;
        let reader = &mut *self.reader;
        Ok(Bounded {
            reader,
            remaining: length,
        })
    }

    fn finish(&mut self) -> Result<(), String> {
        let remaining = self.remaining;
        self.skip(remaining)
    }

    fn field(&mut self) -> Result<Option<(u64, u32)>, String> {
        if self.remaining == 0 {
            return Ok(None);
        }
        let key = self.read_varint()?;
        let field = key >> 3;
        let wire = (key & 7) as u32;
        if field == 0 {
            return Err("a protobuf field number of zero".to_owned());
        }
        Ok(Some((field, wire)))
    }

    fn skip_field(&mut self, wire: u32) -> Result<(), String> {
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
            _ => Err(format!("unsupported protobuf wire type {wire}")),
        }
    }
}

fn scan<R: Read + Seek>(reader: &mut R, capture: Capture) -> Result<Vec<Initializer>, String> {
    reader
        .seek(SeekFrom::Start(0))
        .map_err(|error| format!("seek to the model start: {error}"))?;
    let file_length = reader
        .seek(SeekFrom::End(0))
        .map_err(|error| format!("read the model length: {error}"))?;
    reader
        .seek(SeekFrom::Start(0))
        .map_err(|error| format!("seek to the model start: {error}"))?;

    let mut model = Bounded {
        reader,
        remaining: file_length,
    };
    let mut graph = None;
    while let Some((field, wire)) = model.field()? {
        if field == 7 && wire == 2 {
            let length = model.read_varint()?;
            let mut child = model.enter(length)?;
            graph = Some(scan_graph(&mut child, capture)?);
            child.finish()?;
        } else {
            model.skip_field(wire)?;
        }
    }
    graph.ok_or_else(|| "the model holds no graph field".to_owned())
}

fn scan_graph<R: Read + Seek>(
    graph: &mut Bounded<'_, R>,
    capture: Capture,
) -> Result<Vec<Initializer>, String> {
    let mut initializers = Vec::new();
    while let Some((field, wire)) = graph.field()? {
        if field == 5 && wire == 2 {
            let length = graph.read_varint()?;
            let mut child = graph.enter(length)?;
            initializers.push(scan_tensor(&mut child, capture)?);
            child.finish()?;
        } else {
            graph.skip_field(wire)?;
        }
    }
    Ok(initializers)
}

fn scan_tensor<R: Read + Seek>(
    tensor: &mut Bounded<'_, R>,
    capture: Capture,
) -> Result<Initializer, String> {
    let mut name = String::new();
    let mut data_type = None;
    let mut dims = Vec::new();
    let mut raw_data = None;
    let mut float_data = None;

    while let Some((field, wire)) = tensor.field()? {
        match (field, wire) {
            (1, 0) => dims.push(usize_from(tensor.read_varint()?, "a dimension")?),
            (1, 2) => {
                let length = tensor.read_varint()?;
                let mut packed = tensor.enter(length)?;
                while packed.remaining > 0 {
                    dims.push(usize_from(packed.read_varint()?, "a packed dimension")?);
                }
                packed.finish()?;
            }
            (2, 0) => {
                data_type =
                    Some(i64::try_from(tensor.read_varint()?).map_err(|_| {
                        "an initializer's data_type does not fit in i64".to_owned()
                    })?);
            }
            (8, 2) => {
                let length = usize_from(tensor.read_varint()?, "a tensor name length")?;
                let mut bytes = vec![0u8; length];
                tensor.read_exact(&mut bytes)?;
                name = String::from_utf8(bytes)
                    .map_err(|error| format!("a tensor name is not UTF-8: {error}"))?;
            }
            (9, 2) => {
                let length = tensor.read_varint()?;
                let offset = tensor.position()?;
                tensor.skip(length)?;
                raw_data = Some((offset, usize_from(length, "a raw_data length")?));
            }
            (4, 2) => {
                let length = tensor.read_varint()?;
                if matches!(capture, Capture::Payloads) {
                    let mut bytes = vec![0u8; usize_from(length, "a float_data length")?];
                    tensor.read_exact(&mut bytes)?;
                    float_data = Some(decode_packed_floats(&bytes)?);
                } else {
                    tensor.skip(length)?;
                }
            }
            (4, 5) => {
                let mut bytes = [0u8; 4];
                tensor.read_exact(&mut bytes)?;
                if matches!(capture, Capture::Payloads) {
                    float_data
                        .get_or_insert_with(Vec::new)
                        .push(f32::from_le_bytes(bytes));
                }
            }
            (_, wire) => tensor.skip_field(wire)?,
        }
    }

    Ok(Initializer {
        name,
        data_type: data_type.ok_or_else(|| "an initializer holds no data_type".to_owned())?,
        dims,
        raw_data,
        float_data,
    })
}

fn usize_from(value: u64, what: &str) -> Result<usize, String> {
    usize::try_from(value).map_err(|_| format!("{what} does not fit in usize"))
}

fn decode_packed_floats(bytes: &[u8]) -> Result<Vec<f32>, String> {
    if !bytes.len().is_multiple_of(4) {
        return Err(format!(
            "packed float_data holds {} bytes, not a multiple of four",
            bytes.len()
        ));
    }
    let (chunks, remainder) = bytes.as_chunks::<4>();
    debug_assert!(remainder.is_empty());
    Ok(chunks
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect())
}
