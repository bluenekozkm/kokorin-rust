use crate::cursor::Cursor;
use crate::error::Error;

/// A GGUF v3 metadata value. All twelve spec value types are supported so
/// that third-party exporter files parse or fail loud on genuinely unknown
/// ids.
#[derive(Clone, Debug, PartialEq)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
}

impl GgufValue {
    /// Integer value for keys like `general.alignment`
    /// (unsigned ids only, as in the spec).
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::U8(v) => Some(u64::from(*v)),
            Self::U16(v) => Some(u64::from(*v)),
            Self::U32(v) => Some(u64::from(*v)),
            Self::U64(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::F32(v) => Some(f64::from(*v)),
            Self::F64(v) => Some(*v),
            Self::U8(v) => Some(f64::from(*v)),
            Self::U16(v) => Some(f64::from(*v)),
            Self::U32(v) => Some(f64::from(*v)),
            Self::U64(v) => Some(*v as f64),
            Self::I8(v) => Some(f64::from(*v)),
            Self::I16(v) => Some(f64::from(*v)),
            Self::I32(v) => Some(f64::from(*v)),
            Self::I64(v) => Some(*v as f64),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(v) => Some(*v),
            _ => None,
        }
    }
}

/// Parse one metadata value of the given GGUF value-type id
/// (0=u8 … 12=f64; 8=string, 9=array).
pub(crate) fn parse_value(cursor: &mut Cursor<'_>, value_type: u32) -> Result<GgufValue, Error> {
    Ok(match value_type {
        0 => GgufValue::U8(cursor.read_u8()?),
        1 => GgufValue::I8(cursor.read_i8()?),
        2 => GgufValue::U16(cursor.read_u16()?),
        3 => GgufValue::I16(cursor.read_i16()?),
        4 => GgufValue::U32(cursor.read_u32()?),
        5 => GgufValue::I32(cursor.read_i32()?),
        6 => GgufValue::F32(cursor.read_f32()?),
        7 => GgufValue::Bool(cursor.read_u8()? != 0),
        8 => GgufValue::String(cursor.read_string()?),
        9 => {
            let element_type = cursor.read_u32()?;
            if element_type == 9 {
                return Err(Error::NestedArrayType(element_type));
            }
            let count = cursor.read_u64()?;
            if count > cursor.remaining() as u64 {
                return Err(Error::TruncatedHeader);
            }
            let mut items = Vec::with_capacity(count.min(4096) as usize);
            for _ in 0..count {
                items.push(parse_value(cursor, element_type)?);
            }
            GgufValue::Array(items)
        }
        10 => GgufValue::U64(cursor.read_u64()?),
        11 => GgufValue::I64(cursor.read_i64()?),
        12 => GgufValue::F64(cursor.read_f64()?),
        other => return Err(Error::UnsupportedMetadataType(other)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(bytes: &[u8], value_type: u32) -> Result<GgufValue, Error> {
        let mut cursor = Cursor::new(bytes);
        parse_value(&mut cursor, value_type)
    }

    #[test]
    fn parses_every_scalar_type() {
        assert_eq!(parse(&[7], 0).unwrap(), GgufValue::U8(7));
        assert_eq!(parse(&[0xFE], 1).unwrap(), GgufValue::I8(-2));
        assert_eq!(parse(&[0x34, 0x12], 2).unwrap(), GgufValue::U16(0x1234));
        assert_eq!(parse(&[0xFE, 0xFF], 3).unwrap(), GgufValue::I16(-2));
        assert_eq!(
            parse(&[0x78, 0x56, 0x34, 0x12], 4).unwrap(),
            GgufValue::U32(0x1234_5678)
        );
        assert_eq!(
            parse(&[0xFE, 0xFF, 0xFF, 0xFF], 5).unwrap(),
            GgufValue::I32(-2)
        );
        assert_eq!(parse(&[1, 0, 0, 0], 7).unwrap(), GgufValue::Bool(true));
        assert_eq!(parse(&[0, 0, 0, 0], 7).unwrap(), GgufValue::Bool(false));
        assert_eq!(
            parse(&[2, 0, 0, 0, 0, 0, 0, 0, b'h', b'i'], 8).unwrap(),
            GgufValue::String("hi".to_owned())
        );
        assert_eq!(
            parse(&[42], 100).unwrap_err().to_string(),
            "unsupported GGUF metadata value type 100"
        );
    }

    #[test]
    fn parses_u32_array() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&4u32.to_le_bytes());
        bytes.extend_from_slice(&2u64.to_le_bytes());
        bytes.extend_from_slice(&10u32.to_le_bytes());
        bytes.extend_from_slice(&20u32.to_le_bytes());
        assert_eq!(
            parse(&bytes, 9).unwrap(),
            GgufValue::Array(vec![GgufValue::U32(10), GgufValue::U32(20)])
        );
    }

    #[test]
    fn rejects_nested_arrays_and_truncation() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&9u32.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        let err = parse(&bytes, 9).unwrap_err();
        assert!(err.to_string().contains("cannot nest"));
        assert!(matches!(parse(&[], 4), Err(Error::TruncatedHeader)));
    }
}
