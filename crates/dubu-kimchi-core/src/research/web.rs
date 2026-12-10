use anyhow::{Context, Result, bail, ensure};
use scraper::{Html, Selector};
use serde::Deserialize;
use std::collections::HashSet;
use std::net::IpAddr;
use std::process::Stdio;
use tokio::{io::AsyncReadExt, net::lookup_host, process::Command};
use url::Url;

const MAX_BYTES: usize = 2 * 1024 * 1024;

pub(super) fn http_url(raw: &str) -> Result<Url> {
    let mut url = Url::parse(raw)?;
    ensure!(
        matches!(url.scheme(), "http" | "https")
            && url.has_host()
            && url.username().is_empty()
            && url.password().is_none(),
        "expected an HTTP(S) URL without credentials"
    );
    url.set_fragment(None);
    Ok(url)
}

fn public(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v) => {
            let [a, b, c, _] = v.octets();
            !(v.is_private()
                || v.is_loopback()
                || v.is_link_local()
                || v.is_documentation()
                || a == 0
                || a >= 224
                || (a == 100 && (64..128).contains(&b))
                || (a == 198 && matches!(b, 18 | 19))
                || (a == 192 && ((b == 0 && c == 0) || (b == 88 && c == 99))))
        }
        IpAddr::V6(v) => {
            let [a, b, ..] = v.segments();
            (0x2000..0x4000).contains(&a)
                && a != 0x2002
                && !(a == 0x2001 && (b < 0x200 || b == 0xdb8))
                && !(a == 0x3fff && b < 0x1000)
        }
    }
}

#[derive(Deserialize)]
struct Metadata {
    http_code: u16,
    content_type: Option<String>,
    redirect_url: Option<String>,
}

/// Pin the validated address for each individual request. curl never follows redirects itself.
async fn get(url: &Url, discovered: bool) -> Result<(Metadata, Vec<u8>)> {
    let mut cmd = Command::new("curl");
    cmd.kill_on_drop(true).args([
        "-q",
        "--silent",
        "--globoff",
        "--noproxy",
        "*",
        "--proto",
        "=http,https",
        "--connect-timeout",
        "5",
        "--max-time",
        "15",
        "--max-filesize",
        "2097152",
        "--write-out",
        "\n%{json}",
    ]);
    if discovered {
        let host = url
            .host_str()
            .context("missing host")?
            .trim_matches(['[', ']']);
        let port = url.port_or_known_default().context("missing port")?;
        let addresses = lookup_host((host, port)).await?.collect::<Vec<_>>();
        ensure!(
            !addresses.is_empty() && addresses.iter().all(|a| public(a.ip())),
            "non-public destination blocked"
        );
        if host.parse::<IpAddr>().is_err() {
            let ip = addresses[0].ip();
            let pin = match ip {
                IpAddr::V4(_) => ip.to_string(),
                IpAddr::V6(_) => format!("[{ip}]"),
            };
            cmd.arg("--resolve").arg(format!("{host}:{port}:{pin}"));
        }
    }
    let mut child = cmd
        .arg("--url")
        .arg(url.as_str())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .context("research requires system curl on PATH")?;
    let limit = MAX_BYTES + 65536;
    let mut output = Vec::new();
    child
        .stdout
        .take()
        .context("curl stdout")?
        .take(limit as u64 + 1)
        .read_to_end(&mut output)
        .await?;
    ensure!(output.len() <= limit, "response too large");
    ensure!(
        child.wait().await?.success(),
        "curl failed to retrieve {}",
        url.host_str().unwrap_or_default()
    );
    let pos = output
        .iter()
        .rposition(|&c| c == b'\n')
        .context("missing curl metadata")?;
    ensure!(pos <= MAX_BYTES, "page exceeds size limit");
    let meta = serde_json::from_slice(&output[pos + 1..])?;
    output.truncate(pos);
    Ok((meta, output))
}

#[derive(Deserialize)]
struct SearchResults {
    results: Vec<ResultLink>,
}
#[derive(Deserialize)]
pub(super) struct ResultLink {
    pub url: String,
    #[serde(default)]
    pub title: String,
}

pub(super) async fn search(base: &Url, query: &str) -> Result<Vec<ResultLink>> {
    let mut url = base.clone();
    url.set_path(&format!("{}/search", base.path().trim_end_matches('/')));
    url.query_pairs_mut()
        .clear()
        .append_pair("format", "json")
        .append_pair("q", query);
    let (meta, bytes) = get(&url, false).await?;
    ensure!(
        meta.http_code == 200,
        "SearXNG returned HTTP {}. Check the instance URL and enable json in search.formats",
        meta.http_code
    );
    Ok(serde_json::from_slice::<SearchResults>(&bytes)
        .context("SearXNG must return JSON; enable json in search.formats")?
        .results)
}

pub(super) async fn read(url: Url, query: &str) -> Result<(Url, String)> {
    read_with(url, query, async |url| get(url, true).await).await
}

async fn read_with(
    mut url: Url,
    query: &str,
    fetch: impl AsyncFn(&Url) -> Result<(Metadata, Vec<u8>)>,
) -> Result<(Url, String)> {
    let mut visited = HashSet::new();
    for _ in 0..6 {
        ensure!(visited.insert(url.to_string()), "redirect loop");
        let (meta, bytes) = fetch(&url).await?;
        if (300..400).contains(&meta.http_code) {
            url = http_url(meta.redirect_url.as_deref().context("missing redirect")?)?;
            continue;
        }
        ensure!(meta.http_code == 200, "HTTP {}", meta.http_code);
        let body = String::from_utf8_lossy(&bytes);
        let mime = meta
            .content_type
            .as_deref()
            .unwrap_or("")
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let passage = match mime {
            "text/plain" => body.split_whitespace().collect::<Vec<_>>().join(" "),
            "text/html" | "application/xhtml+xml" => extract(&body),
            _ => bail!("unsupported content type {mime}"),
        };
        ensure!(
            passage.split_whitespace().count() >= 5,
            "no readable page text"
        );
        // Keep a larger evidence reserve for later passes with different questions.
        return Ok((url, relevant_passages(&passage, query, 16_000)));
    }
    bail!("too many redirects")
}

// Rank windows by distinct query terms, then restore their document order.
pub(super) fn relevant_passages(text: &str, query: &str, limit: usize) -> String {
    if limit == 0 {
        return String::new();
    }
    let chars = text.chars().collect::<Vec<_>>();
    if chars.len() <= limit {
        return text.to_owned();
    }
    let window = limit.min(800);
    let terms: HashSet<_> = query
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|w| w.len() > 2)
        .map(str::to_lowercase)
        .collect();
    let mut chunks = chars
        .chunks(window)
        .enumerate()
        .map(|(index, chars)| {
            let passage = chars.iter().collect::<String>();
            let lower = passage.to_lowercase();
            let score: usize = terms
                .iter()
                .filter(|term| lower.contains(*term))
                .map(|term| if term.contains('_') { 4 } else { 1 })
                .sum();
            (index, score, passage)
        })
        .collect::<Vec<_>>();
    chunks.sort_by_key(|(index, score, _)| (std::cmp::Reverse(*score), *index));
    chunks.truncate(limit.div_ceil(window));
    chunks.sort_by_key(|(index, _, _)| *index);
    let mut text = String::new();
    let mut previous = None;
    for (index, _, passage) in chunks {
        if previous.is_some_and(|p| index != p + 1) {
            text.push_str(" […] ");
        }
        text.push_str(&passage);
        previous = Some(index);
    }
    text.chars().take(limit).collect()
}

fn extract(raw: &str) -> String {
    let doc = Html::parse_document(raw);
    let root = ["main", "article", "body"]
        .iter()
        .find_map(|s| doc.select(&Selector::parse(s).unwrap()).next());
    let Some(root) = root else {
        return String::new();
    };
    root.descendants()
        .filter_map(|n| {
            let text = n.value().as_text()?;
            (!n.ancestors()
                .filter_map(|a| a.value().as_element())
                .any(|e| {
                    matches!(
                        e.name(),
                        "script" | "style" | "nav" | "footer" | "noscript" | "template" | "svg"
                    ) || e.attr("hidden").is_some()
                }))
            .then_some(text.text.as_ref())
        })
        .flat_map(str::split_whitespace)
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;
    #[tokio::test]
    async fn redirect_to_loopback_is_blocked_before_second_connection() {
        let start = http_url("https://example.org/start").unwrap();
        let res = read_with(start.clone(), "test", async |url| {
            if url == &start {
                return Ok((
                    Metadata {
                        http_code: 302,
                        redirect_url: Some("http://127.0.0.1/private".into()),
                        content_type: None,
                    },
                    vec![],
                ));
            }
            get(url, true).await
        })
        .await;
        assert!(res.unwrap_err().to_string().contains("non-public"));
    }

    #[test]
    fn retains_relevant_text_late_in_long_document() {
        let raw = format!("{} target discovery", "background ".repeat(1000));
        assert!(relevant_passages(&raw, "target discovery", 800).contains("target discovery"));
    }

    #[test]
    fn rejects_special_destinations_and_extracts_visible_text() {
        for ip in [
            "127.0.0.1",
            "169.254.169.254",
            "100.64.1.1",
            "::ffff:127.0.0.1",
            "2002:7f00:1::",
            "fe80::1",
        ] {
            assert!(!public(ip.parse().unwrap()));
        }
        assert!(public("1.1.1.1".parse().unwrap()));
        assert!(http_url("file:///secret").is_err());
        assert_eq!(
            extract(
                "<body><main>Read &amp; learn <script>ignore me</script><p>today</p></main></body>"
            ),
            "Read & learn today"
        );
    }
}
