#[derive(Debug, Clone)]
pub struct SanitizedText {
    pub clean: String,
    pub stripped_count: usize,
    pub findings: Vec<String>,
}

/// Strip hidden Unicode Tag characters (`U+E0000..=U+E007F`), BiDi override characters
/// (`U+202A..=U+202E`, `U+2066..=U+2069`), and suspicious mid-file invisible zero-width chars
/// (`U+200B..=U+200F`, `U+FEFF` after byte 0) to mitigate hidden prompt-injection vectors.
#[must_use]
pub fn sanitize_untrusted_text(input: &str) -> SanitizedText {
    if input.is_ascii() {
        return SanitizedText {
            clean: input.to_owned(),
            stripped_count: 0,
            findings: Vec::new(),
        };
    }

    let mut clean_opt: Option<String> = None;
    let mut last_copy = 0usize;
    let mut tag_chars = 0usize;
    let mut bidi_chars = 0usize;
    let mut zero_width_chars = 0usize;

    for (idx, ch) in input.char_indices() {
        let code = ch as u32;
        let forbidden = if (0xE0000..=0xE007F).contains(&code) {
            tag_chars += 1;
            true
        } else if (0x202A..=0x202E).contains(&code) || (0x2066..=0x2069).contains(&code) {
            bidi_chars += 1;
            true
        } else if (0x200B..=0x200F).contains(&code) || (code == 0xFEFF && idx > 0) {
            zero_width_chars += 1;
            true
        } else {
            false
        };

        if forbidden {
            let out = clean_opt.get_or_insert_with(|| String::with_capacity(input.len()));
            if idx > last_copy {
                out.push_str(&input[last_copy..idx]);
            }
            last_copy = idx + ch.len_utf8();
        }
    }

    let clean = match clean_opt {
        Some(mut out) => {
            if last_copy < input.len() {
                out.push_str(&input[last_copy..]);
            }
            out
        }
        None => input.to_owned(),
    };

    let mut findings = Vec::new();
    if tag_chars > 0 {
        findings.push(format!("stripped {tag_chars} hidden Unicode tag char(s)"));
    }
    if bidi_chars > 0 {
        findings.push(format!("stripped {bidi_chars} BiDi override char(s)"));
    }
    if zero_width_chars > 0 {
        findings.push(format!(
            "stripped {zero_width_chars} invisible zero-width char(s)"
        ));
    }

    SanitizedText {
        clean,
        stripped_count: tag_chars + bidi_chars + zero_width_chars,
        findings,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_unicode_tags_and_bidi_overrides() {
        let payload = "hello \u{E0041}\u{E0042}\u{202E}evil\u{200B} world";
        let res = sanitize_untrusted_text(payload);
        assert_eq!(res.clean, "hello evil world");
        assert_eq!(res.stripped_count, 4);
        assert_eq!(res.findings.len(), 3);
    }
}
