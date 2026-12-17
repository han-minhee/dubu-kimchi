use std::fs::File;
use std::io::Read;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use sha2::{Digest, Sha256};

use crate::path_util::display_path_slash;
use crate::sandbox::policy::ensure_within_worktree;
use crate::types::{ImageAttachment, ImageDetail};

const B64_TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Pure-Rust RFC 4648 standard Base64 encoder (zero C dependencies).
#[must_use]
pub fn encode_base64(bytes: &[u8]) -> String {
    if bytes.is_empty() {
        return String::new();
    }
    let out_len = bytes.len().div_ceil(3) * 4;
    let mut out = String::with_capacity(out_len);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as usize;
        let b1 = chunk.get(1).copied().unwrap_or(0) as usize;
        let b2 = chunk.get(2).copied().unwrap_or(0) as usize;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(B64_TABLE[(n >> 18) & 0x3f] as char);
        out.push(B64_TABLE[(n >> 12) & 0x3f] as char);
        if chunk.len() > 1 {
            out.push(B64_TABLE[(n >> 6) & 0x3f] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(B64_TABLE[n & 0x3f] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// Detect supported raster image format (`image/png`, `image/jpeg`, `image/gif`, `image/webp`)
/// from magic bytes and extract `(mime_type, width, height)` when present in headers.
#[must_use]
pub fn detect_image_info(bytes: &[u8]) -> Option<(&'static str, Option<u32>, Option<u32>)> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        let dims = parse_png_dimensions(bytes);
        return Some(("image/png", dims.map(|d| d.0), dims.map(|d| d.1)));
    }
    if bytes.starts_with(&[0xFF, 0xD8]) {
        let dims = parse_jpeg_dimensions(bytes);
        return Some(("image/jpeg", dims.map(|d| d.0), dims.map(|d| d.1)));
    }
    if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        let dims = parse_gif_dimensions(bytes);
        return Some(("image/gif", dims.map(|d| d.0), dims.map(|d| d.1)));
    }
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        let dims = parse_webp_dimensions(bytes);
        return Some(("image/webp", dims.map(|d| d.0), dims.map(|d| d.1)));
    }
    None
}

fn parse_png_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    if bytes.len() < 24 || &bytes[12..16] != b"IHDR" {
        return None;
    }
    let w = u32::from_be_bytes(bytes[16..20].try_into().ok()?);
    let h = u32::from_be_bytes(bytes[20..24].try_into().ok()?);
    (w > 0 && h > 0).then_some((w, h))
}

fn parse_gif_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    if bytes.len() < 10 {
        return None;
    }
    let w = u16::from_le_bytes(bytes[6..8].try_into().ok()?) as u32;
    let h = u16::from_le_bytes(bytes[8..10].try_into().ok()?) as u32;
    (w > 0 && h > 0).then_some((w, h))
}

fn parse_jpeg_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    let mut i = 2usize;
    while i + 1 < bytes.len() {
        while i < bytes.len() && bytes[i] != 0xFF {
            i += 1;
        }
        while i < bytes.len() && bytes[i] == 0xFF {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let marker = bytes[i];
        i += 1;
        // Standalone markers without length field
        if marker == 0x00 || marker == 0x01 || (0xD0..=0xD9).contains(&marker) {
            if marker == 0xD9 {
                break;
            }
            continue;
        }
        if i + 2 > bytes.len() {
            break;
        }
        let seg_len = u16::from_be_bytes([bytes[i], bytes[i + 1]]) as usize;
        if seg_len < 2 || i + seg_len > bytes.len() {
            break;
        }
        // SOF0..SOF3, SOF5..SOF7, SOF9..SOF11, SOF13..SOF15
        let is_sof = matches!(
            marker,
            0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF
        );
        if is_sof && seg_len >= 7 {
            let h = u16::from_be_bytes([bytes[i + 3], bytes[i + 4]]) as u32;
            let w = u16::from_be_bytes([bytes[i + 5], bytes[i + 6]]) as u32;
            return (w > 0 && h > 0).then_some((w, h));
        }
        if marker == 0xDA {
            // Start of Scan: image data follows
            break;
        }
        i += seg_len;
    }
    None
}

fn parse_webp_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    if bytes.len() < 30 {
        return None;
    }
    match &bytes[12..16] {
        b"VP8X" => {
            // Canvas width-1 (24-bit LE) at 24..27, height-1 at 27..30
            let w = 1 + (bytes[24] as u32 | ((bytes[25] as u32) << 8) | ((bytes[26] as u32) << 16));
            let h = 1 + (bytes[27] as u32 | ((bytes[28] as u32) << 8) | ((bytes[29] as u32) << 16));
            Some((w, h))
        }
        b"VP8L" => {
            if bytes[20] != 0x2F {
                return None;
            }
            let bits = u32::from_le_bytes(bytes[21..25].try_into().ok()?);
            let w = (bits & 0x3FFF) + 1;
            let h = ((bits >> 14) & 0x3FFF) + 1;
            Some((w, h))
        }
        b"VP8 " => {
            // Keyframe start code 0x9D 0x01 0x2A at bytes 23..26
            if bytes.len() >= 30 && bytes[23] == 0x9D && bytes[24] == 0x01 && bytes[25] == 0x2A {
                let w = (u16::from_le_bytes([bytes[26], bytes[27]]) & 0x3FFF) as u32;
                let h = (u16::from_le_bytes([bytes[28], bytes[29]]) & 0x3FFF) as u32;
                return (w > 0 && h > 0).then_some((w, h));
            }
            None
        }
        _ => None,
    }
}

/// Sniff the first 32 bytes of a file to see if it is a supported raster image.
#[must_use]
pub fn sniff_image_mime(path: &Path) -> Option<&'static str> {
    let mut file = File::open(path).ok()?;
    let mut buf = [0u8; 32];
    let n = file.read(&mut buf).ok()?;
    detect_image_info(&buf[..n]).map(|(mime, _, _)| mime)
}

/// Load a PNG, JPEG, GIF, or WebP image safely, checking size limits before reading
/// and validating magic bytes before Base64 encoding.
pub fn load_image_attachment(
    base_dir: &Path,
    path: &str,
    detail: ImageDetail,
    max_bytes: usize,
    enforce_worktree: bool,
) -> Result<ImageAttachment> {
    let resolved = if enforce_worktree {
        ensure_within_worktree(base_dir, Path::new(path))?
    } else {
        let p = Path::new(path);
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            base_dir.join(p)
        }
    };

    let meta = std::fs::metadata(&resolved)
        .with_context(|| format!("failed to stat image {}", resolved.display()))?;
    ensure!(
        meta.is_file(),
        "image path is not a file: {}",
        resolved.display()
    );
    let file_len = meta.len() as usize;
    ensure!(file_len > 0, "image file is empty: {}", resolved.display());
    ensure!(
        file_len <= max_bytes,
        "image `{}` is {} bytes, exceeding configured max_image_bytes ({} bytes)",
        resolved.display(),
        file_len,
        max_bytes
    );

    let bytes = std::fs::read(&resolved)
        .with_context(|| format!("failed to read image {}", resolved.display()))?;
    let Some((mime, width, height)) = detect_image_info(&bytes) else {
        bail!(
            "unsupported or unrecognized image format for `{}` (supported: PNG, JPEG, GIF, WebP)",
            resolved.display()
        );
    };

    let mut hasher = Sha256::new();
    hasher.update(&bytes);
    let sha256 = hex::encode(hasher.finalize());
    let data_base64 = encode_base64(&bytes);

    let rel_display = resolved
        .strip_prefix(base_dir)
        .map_or_else(|_| display_path_slash(&resolved), display_path_slash);

    Ok(ImageAttachment {
        path: rel_display,
        mime_type: mime.to_owned(),
        width,
        height,
        bytes: bytes.len(),
        sha256,
        detail,
        data_base64: Some(data_base64),
    })
}

/// Conservative prompt-token estimate for an image attachment.
#[must_use]
pub fn estimate_image_tokens(att: &ImageAttachment, fixed_override: usize) -> usize {
    if fixed_override > 0 {
        return fixed_override;
    }
    if att.detail == ImageDetail::Low {
        return 256;
    }
    if let (Some(w), Some(h)) = (att.width, att.height) {
        let mut wf = w as f64;
        let mut hf = h as f64;
        let max_side = wf.max(hf);
        if max_side > 2048.0 {
            let scale = 2048.0 / max_side;
            wf *= scale;
            hf *= scale;
        }
        let min_side = wf.min(hf);
        if min_side > 768.0 {
            let scale = 768.0 / min_side;
            wf *= scale;
            hf *= scale;
        }
        let tiles_w = (wf / 512.0).ceil().max(1.0) as usize;
        let tiles_h = (hf / 512.0).ceil().max(1.0) as usize;
        return 85 + 170 * tiles_w.saturating_mul(tiles_h);
    }
    1024
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn base64_matches_rfc4648_test_vectors() {
        assert_eq!(encode_base64(b""), "");
        assert_eq!(encode_base64(b"f"), "Zg==");
        assert_eq!(encode_base64(b"fo"), "Zm8=");
        assert_eq!(encode_base64(b"foo"), "Zm9v");
        assert_eq!(encode_base64(b"foob"), "Zm9vYg==");
        assert_eq!(encode_base64(b"fooba"), "Zm9vYmE=");
        assert_eq!(encode_base64(b"foobar"), "Zm9vYmFy");
    }

    #[test]
    fn detects_png_gif_jpeg_and_webp_dimensions() {
        // Minimal 16x24 PNG header
        let mut png = Vec::from(&b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"[..]);
        png.extend_from_slice(&16u32.to_be_bytes());
        png.extend_from_slice(&24u32.to_be_bytes());
        png.extend_from_slice(&[8, 6, 0, 0, 0]);
        assert_eq!(
            detect_image_info(&png),
            Some(("image/png", Some(16), Some(24)))
        );

        // Minimal 320x200 GIF89a header
        let mut gif = Vec::from(&b"GIF89a"[..]);
        gif.extend_from_slice(&320u16.to_le_bytes());
        gif.extend_from_slice(&200u16.to_le_bytes());
        assert_eq!(
            detect_image_info(&gif),
            Some(("image/gif", Some(320), Some(200)))
        );

        // Minimal JPEG with APP0 + SOF0 (640x480)
        let jpeg = vec![
            0xFF, 0xD8, // SOI
            0xFF, 0xE0, 0x00, 0x04, 0x00, 0x00, // APP0 len=4
            0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x01, 0xE0, 0x02, 0x80, 0x01, 0x01, 0x11,
            0x00, // SOF0 480x640
            0xFF, 0xD9, // EOI
        ];
        assert_eq!(
            detect_image_info(&jpeg),
            Some(("image/jpeg", Some(640), Some(480)))
        );

        // Minimal WebP VP8X (100x50 -> stored as w-1=99, h-1=49)
        let mut webp = Vec::from(&b"RIFF\x1e\x00\x00\x00WEBPVP8X"[..]);
        webp.extend_from_slice(&10u32.to_le_bytes()); // chunk size
        webp.extend_from_slice(&[0u8; 4]); // flags
        webp.extend_from_slice(&[99, 0, 0]); // width - 1
        webp.extend_from_slice(&[49, 0, 0]); // height - 1
        assert_eq!(
            detect_image_info(&webp),
            Some(("image/webp", Some(100), Some(50)))
        );
    }

    #[test]
    fn load_image_attachment_enforces_size_and_format() {
        let dir = tempdir().unwrap();
        let mut png = Vec::from(&b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"[..]);
        png.extend_from_slice(&1024u32.to_be_bytes());
        png.extend_from_slice(&768u32.to_be_bytes());
        png.extend_from_slice(&[8, 6, 0, 0, 0]);
        std::fs::write(dir.path().join("shot.png"), &png).unwrap();
        std::fs::write(dir.path().join("notes.txt"), b"plain text").unwrap();

        let att = load_image_attachment(dir.path(), "shot.png", ImageDetail::High, 4096, true)
            .expect("valid png");
        assert_eq!(att.mime_type, "image/png");
        assert_eq!(att.width, Some(1024));
        assert_eq!(att.height, Some(768));
        assert!(att.data_base64.is_some());
        // 1024x768 -> 2x2 tiles -> 85 + 170*4 = 765 tokens
        assert_eq!(estimate_image_tokens(&att, 0), 765);

        let too_big = load_image_attachment(dir.path(), "shot.png", ImageDetail::Low, 8, true);
        assert!(too_big.is_err());

        let not_img = load_image_attachment(dir.path(), "notes.txt", ImageDetail::Auto, 4096, true);
        assert!(not_img.is_err());
    }
}
