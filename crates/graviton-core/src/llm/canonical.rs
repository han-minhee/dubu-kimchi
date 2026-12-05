use std::collections::BTreeMap;

use serde_json::Value;
use sha2::{Digest, Sha256};

/// Recursively sort all JSON object keys using a `BTreeMap` to guarantee
/// byte-for-byte deterministic serialization across runs and phases.
#[must_use]
pub fn canonicalize_value(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut sorted = BTreeMap::new();
            for (k, v) in map {
                sorted.insert(k.clone(), canonicalize_value(v));
            }
            let mut out = serde_json::Map::new();
            for (k, v) in sorted {
                out.insert(k, v);
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(canonicalize_value).collect()),
        _ => value.clone(),
    }
}

/// Serialize a JSON value with recursively sorted keys and no extra whitespace.
#[must_use]
pub fn to_canonical_json(value: &Value) -> String {
    let canonical = canonicalize_value(value);
    serde_json::to_string(&canonical).unwrap_or_else(|_| "null".to_owned())
}

/// Compute lowercase hexadecimal SHA-256 of UTF-8 text.
#[must_use]
pub fn sha256_hex(input: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(input.as_bytes());
    hex::encode(hasher.finalize())
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn canonical_json_is_key_order_invariant() {
        let a = json!({
            "z": 1,
            "a": {"d": true, "b": [1, {"y": 2, "x": 3}]}
        });
        let b = json!({
            "a": {"b": [1, {"x": 3, "y": 2}], "d": true},
            "z": 1
        });
        assert_eq!(to_canonical_json(&a), to_canonical_json(&b));
        assert_eq!(
            sha256_hex(&to_canonical_json(&a)),
            sha256_hex(&to_canonical_json(&b))
        );
    }
}
