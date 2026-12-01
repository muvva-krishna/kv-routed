use serde_json::Value;
use xxhash_rust::xxh3::xxh3_64;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixInfo {
    pub model: Option<String>,
    pub prefix_key: Option<u64>,
    pub canonical_len: usize,
}

/// Extracts a canonical prompt prefix from OpenAI-compatible `/v1/chat/completions`
/// or `/v1/completions` JSON bodies and hashes block-aligned prefix bytes with `xxh3_64`.
///
/// Non-JSON bodies or requests without prompt/messages return `prefix_key: None`
/// so the router can fall back cleanly without failing the request.
pub fn extract_prefix(body: &[u8], block_bytes: usize, max_bytes: usize) -> PrefixInfo {
    let Ok(val) = serde_json::from_slice::<Value>(body) else {
        return PrefixInfo {
            model: None,
            prefix_key: None,
            canonical_len: 0,
        };
    };

    let model = val
        .get("model")
        .and_then(|v| v.as_str())
        .map(ToString::to_string);

    let mut canonical = Vec::with_capacity(max_bytes.min(512));
    if let Some(m) = &model {
        canonical.extend_from_slice(m.as_bytes());
        canonical.push(0);
    }

    let mut has_prompt = false;
    if let Some(messages) = val.get("messages").and_then(|v| v.as_array()) {
        for msg in messages {
            let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("");
            if !role.is_empty() {
                canonical.extend_from_slice(role.as_bytes());
                canonical.push(b':');
            }
            if let Some(content) = msg.get("content") {
                append_content(&mut canonical, content, max_bytes);
                has_prompt = true;
            }
            canonical.push(b'\n');
            if canonical.len() >= max_bytes {
                break;
            }
        }
    } else if let Some(prompt) = val.get("prompt") {
        append_content(&mut canonical, prompt, max_bytes);
        has_prompt = true;
    }

    if !has_prompt || canonical.is_empty() {
        return PrefixInfo {
            model,
            prefix_key: None,
            canonical_len: 0,
        };
    }

    let capped_len = canonical.len().min(max_bytes);
    let aligned_len = if block_bytes > 0 && capped_len >= block_bytes {
        (capped_len / block_bytes) * block_bytes
    } else {
        capped_len
    };

    let key = xxh3_64(&canonical[..aligned_len]);
    PrefixInfo {
        model,
        prefix_key: Some(key),
        canonical_len: aligned_len,
    }
}

fn append_content(buf: &mut Vec<u8>, value: &Value, max_bytes: usize) {
    if buf.len() >= max_bytes {
        return;
    }
    match value {
        Value::String(s) => {
            let remaining = max_bytes.saturating_sub(buf.len());
            let bytes = s.as_bytes();
            let take = bytes.len().min(remaining);
            buf.extend_from_slice(&bytes[..take]);
        }
        Value::Array(arr) => {
            for item in arr {
                if buf.len() >= max_bytes {
                    break;
                }
                if let Some(text) = item.get("text").and_then(|v| v.as_str()) {
                    let remaining = max_bytes.saturating_sub(buf.len());
                    let bytes = text.as_bytes();
                    let take = bytes.len().min(remaining);
                    buf.extend_from_slice(&bytes[..take]);
                } else if let Some(s) = item.as_str() {
                    let remaining = max_bytes.saturating_sub(buf.len());
                    let bytes = s.as_bytes();
                    let take = bytes.len().min(remaining);
                    buf.extend_from_slice(&bytes[..take]);
                }
            }
        }
        _ => {}
    }
}
