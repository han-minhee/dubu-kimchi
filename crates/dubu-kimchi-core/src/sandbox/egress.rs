use std::net::{IpAddr, SocketAddr};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::Result;
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::oneshot;

use crate::config::EgressPolicy;

const MAX_HEADER_COUNT: usize = 64;
const MAX_HEADER_BYTES: usize = 16 * 1024;
const UPSTREAM_CONNECT_TIMEOUT: Duration = Duration::from_secs(15);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EgressEvent {
    pub host: String,
    pub port: u16,
    pub allowed: bool,
}

/// Loopback HTTP & HTTPS CONNECT allowlist proxy injected into sandboxed commands via
/// `HTTP_PROXY` / `HTTPS_PROXY` / `ALL_PROXY`.
pub struct EgressProxy {
    addr: SocketAddr,
    events: Arc<Mutex<Vec<EgressEvent>>>,
    shutdown_tx: Option<oneshot::Sender<()>>,
}

impl EgressProxy {
    pub async fn start(policy: EgressPolicy) -> Result<Self> {
        Self::start_with_blocked_ports(policy, Vec::new()).await
    }

    pub async fn start_with_blocked_ports(
        policy: EgressPolicy,
        blocked_localhost_ports: Vec<u16>,
    ) -> Result<Self> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let events = Arc::new(Mutex::new(Vec::new()));
        let events_clone = Arc::clone(&events);
        let blocked_ports = Arc::new(blocked_localhost_ports);
        let (shutdown_tx, mut shutdown_rx) = oneshot::channel::<()>();

        tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = &mut shutdown_rx => break,
                    accept_res = listener.accept() => {
                        let Ok((stream, _)) = accept_res else { break };
                        let pol = policy.clone();
                        let ports = Arc::clone(&blocked_ports);
                        let ev = Arc::clone(&events_clone);
                        tokio::spawn(async move {
                            let _ = handle_proxy_conn(stream, pol, ports, ev).await;
                        });
                    }
                }
            }
        });

        Ok(Self {
            addr,
            events,
            shutdown_tx: Some(shutdown_tx),
        })
    }

    #[must_use]
    pub fn proxy_url(&self) -> String {
        format!("http://{}", self.addr)
    }

    #[must_use]
    pub fn events(&self) -> Vec<EgressEvent> {
        self.events
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    #[must_use]
    pub fn blocked_count(&self) -> usize {
        self.events
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .filter(|e| !e.allowed)
            .count()
    }
}

impl Drop for EgressProxy {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
    }
}

#[derive(Debug)]
enum HeaderReadError {
    TooManyHeaders,
    HeadersTooLarge,
    InvalidUtf8,
    Io(std::io::Error),
}

async fn read_bounded_line<R: AsyncBufRead + Unpin>(
    reader: &mut R,
    max_bytes: usize,
) -> Result<Option<Vec<u8>>, HeaderReadError> {
    let mut line = Vec::new();
    loop {
        let buf = reader.fill_buf().await.map_err(HeaderReadError::Io)?;
        if buf.is_empty() {
            return if line.is_empty() {
                Ok(None)
            } else {
                Ok(Some(line))
            };
        }
        let newline_pos = buf.iter().position(|&b| b == b'\n');
        let take = newline_pos.map_or(buf.len(), |idx| idx + 1);
        if line.len().saturating_add(take) > max_bytes {
            return Err(HeaderReadError::HeadersTooLarge);
        }
        line.extend_from_slice(&buf[..take]);
        reader.consume(take);
        if newline_pos.is_some() {
            return Ok(Some(line));
        }
    }
}

async fn read_request_head<R: AsyncBufRead + Unpin>(
    reader: &mut R,
) -> Result<Option<(String, Vec<String>)>, HeaderReadError> {
    let Some(req_bytes) = read_bounded_line(reader, MAX_HEADER_BYTES).await? else {
        return Ok(None);
    };
    let request_line = String::from_utf8(req_bytes).map_err(|_| HeaderReadError::InvalidUtf8)?;
    let mut remaining_bytes = MAX_HEADER_BYTES;
    let mut headers = Vec::new();
    loop {
        let Some(line_bytes) = read_bounded_line(reader, remaining_bytes).await? else {
            break;
        };
        if line_bytes == b"\r\n" || line_bytes == b"\n" {
            break;
        }
        if headers.len() >= MAX_HEADER_COUNT {
            return Err(HeaderReadError::TooManyHeaders);
        }
        remaining_bytes = remaining_bytes.saturating_sub(line_bytes.len());
        let line = String::from_utf8(line_bytes).map_err(|_| HeaderReadError::InvalidUtf8)?;
        headers.push(line);
    }
    Ok(Some((request_line, headers)))
}

async fn send_http_error(client: &mut TcpStream, status: &str, body: &[u8]) -> Result<()> {
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    client.write_all(resp.as_bytes()).await?;
    client.write_all(body).await?;
    client.shutdown().await?;
    Ok(())
}

async fn handle_proxy_conn(
    stream: TcpStream,
    policy: EgressPolicy,
    blocked_localhost_ports: Arc<Vec<u16>>,
    events: Arc<Mutex<Vec<EgressEvent>>>,
) -> Result<()> {
    let mut reader = BufReader::new(stream);
    let (request_line, headers) = match read_request_head(&mut reader).await {
        Ok(Some(head)) => head,
        Ok(None) => return Ok(()),
        Err(HeaderReadError::TooManyHeaders | HeaderReadError::HeadersTooLarge) => {
            let mut client = reader.into_inner();
            let _ = send_http_error(
                &mut client,
                "431 Request Header Fields Too Large",
                b"Request headers exceed proxy limits\n",
            )
            .await;
            return Ok(());
        }
        Err(HeaderReadError::InvalidUtf8) => {
            let mut client = reader.into_inner();
            let _ = send_http_error(
                &mut client,
                "400 Bad Request",
                b"Malformed request headers\n",
            )
            .await;
            return Ok(());
        }
        Err(HeaderReadError::Io(e)) => return Err(e.into()),
    };

    let parts: Vec<&str> = request_line.split_whitespace().collect();
    if parts.len() < 2 {
        return Ok(());
    }
    let method = parts[0];
    let target = parts[1];

    let (host, port) = parse_host_port(method, target, &headers);
    let allowed = is_host_allowed_with_ports(&host, port, &policy, &blocked_localhost_ports);
    events
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(EgressEvent {
            host: host.clone(),
            port,
            allowed,
        });

    let leftover = reader.buffer().to_vec();
    let mut client = reader.into_inner();
    if !allowed {
        send_http_error(
            &mut client,
            "403 Forbidden",
            b"Blocked by dubu-kimchi egress policy\n",
        )
        .await?;
        return Ok(());
    }

    let mut upstream = match tokio::time::timeout(
        UPSTREAM_CONNECT_TIMEOUT,
        TcpStream::connect((host.as_str(), port)),
    )
    .await
    {
        Ok(Ok(stream)) => stream,
        Ok(Err(e)) => return Err(e.into()),
        Err(_) => {
            let _ = send_http_error(
                &mut client,
                "504 Gateway Timeout",
                b"Upstream connection timed out\n",
            )
            .await;
            return Ok(());
        }
    };
    if method.eq_ignore_ascii_case("CONNECT") {
        client
            .write_all(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            .await?;
        if !leftover.is_empty() {
            upstream.write_all(&leftover).await?;
        }
        let _ = tokio::io::copy_bidirectional(&mut client, &mut upstream).await;
    } else {
        let path_part = extract_http_path(target);
        let version = parts.get(2).copied().unwrap_or("HTTP/1.1");
        upstream
            .write_all(format!("{method} {path_part} {version}\r\n").as_bytes())
            .await?;
        for h in headers {
            if !h.to_ascii_lowercase().starts_with("proxy-connection:") {
                upstream.write_all(h.as_bytes()).await?;
            }
        }
        upstream.write_all(b"\r\n").await?;
        if !leftover.is_empty() {
            upstream.write_all(&leftover).await?;
        }
        let _ = tokio::io::copy_bidirectional(&mut client, &mut upstream).await;
    }
    let _ = upstream.shutdown().await;
    let _ = AsyncReadExt::read(&mut client, &mut []).await;
    Ok(())
}

fn parse_host_port(method: &str, target: &str, headers: &[String]) -> (String, u16) {
    if method.eq_ignore_ascii_case("CONNECT") {
        return split_host_port(target, 443);
    }
    if target.starts_with('/') {
        for h in headers {
            if let Some((name, val)) = h.split_once(':')
                && name.trim().eq_ignore_ascii_case("host")
            {
                return split_host_port(val.trim(), 80);
            }
        }
    }
    let stripped = target
        .strip_prefix("http://")
        .or_else(|| target.strip_prefix("https://"))
        .unwrap_or(target);
    let authority = stripped.split('/').next().unwrap_or(stripped);
    let default_port = if target.starts_with("https://") {
        443
    } else {
        80
    };
    split_host_port(authority, default_port)
}

fn split_host_port(authority: &str, default_port: u16) -> (String, u16) {
    if let Some(rest) = authority.strip_prefix('[')
        && let Some((host, after)) = rest.split_once(']')
    {
        let port = after
            .strip_prefix(':')
            .and_then(|p| p.parse::<u16>().ok())
            .unwrap_or(default_port);
        return (host.to_ascii_lowercase(), port);
    }
    if let Some((host, port_str)) = authority.rsplit_once(':')
        && let Ok(port) = port_str.parse::<u16>()
    {
        return (host.to_ascii_lowercase(), port);
    }
    (authority.to_ascii_lowercase(), default_port)
}

fn extract_http_path(target: &str) -> String {
    if let Some(rest) = target
        .strip_prefix("http://")
        .or_else(|| target.strip_prefix("https://"))
    {
        if let Some(idx) = rest.find('/') {
            return rest[idx..].to_owned();
        }
        return "/".to_owned();
    }
    target.to_owned()
}

fn is_localhost_host(host: &str) -> bool {
    let h = host.trim().trim_end_matches('.').to_ascii_lowercase();
    if matches!(h.as_str(), "localhost" | "127.0.0.1" | "::1") {
        return true;
    }
    if let Ok(ip) = h.parse::<IpAddr>() {
        return match ip {
            IpAddr::V4(v4) => v4.is_loopback(),
            IpAddr::V6(v6) => {
                v6.is_loopback() || v6.to_ipv4_mapped().is_some_and(|v4| v4.is_loopback())
            }
        };
    }
    false
}

fn host_matches_pattern(host: &str, pattern: &str) -> bool {
    let h = host.trim().trim_end_matches('.').to_ascii_lowercase();
    let pat = pattern.trim().trim_end_matches('.').to_ascii_lowercase();
    if pat.is_empty() || h.is_empty() {
        return false;
    }
    if let Some(suffix) = pat.strip_prefix("*.") {
        if suffix.is_empty() || suffix.contains('*') || h.starts_with('.') {
            return false;
        }
        let dot_suffix = format!(".{suffix}");
        return h.len() > dot_suffix.len() && h.ends_with(&dot_suffix);
    }
    h == pat
}

fn is_host_allowed_with_ports(
    host: &str,
    port: u16,
    policy: &EgressPolicy,
    blocked_localhost_ports: &[u16],
) -> bool {
    let h = host.trim().to_ascii_lowercase();
    if is_localhost_host(&h) && blocked_localhost_ports.contains(&port) {
        return false;
    }
    if policy.allow_localhost && matches!(h.as_str(), "127.0.0.1" | "localhost" | "::1") {
        return true;
    }
    policy
        .allowlist_hosts
        .iter()
        .any(|allowed| host_matches_pattern(&h, allowed))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wildcard_and_exact_host_matching() {
        let policy = EgressPolicy {
            allowlist_hosts: vec!["*.example.com".to_owned(), "api.github.com".to_owned()],
            allow_localhost: false,
            ..EgressPolicy::default()
        };
        assert!(is_host_allowed_with_ports(
            "api.example.com",
            443,
            &policy,
            &[]
        ));
        assert!(is_host_allowed_with_ports(
            "a.b.EXAMPLE.COM.",
            443,
            &policy,
            &[]
        ));
        assert!(!is_host_allowed_with_ports(
            "example.com",
            443,
            &policy,
            &[]
        ));
        assert!(!is_host_allowed_with_ports(
            "evil-example.com",
            443,
            &policy,
            &[]
        ));
        assert!(!is_host_allowed_with_ports(
            ".example.com",
            443,
            &policy,
            &[]
        ));
        assert!(is_host_allowed_with_ports(
            "api.github.com",
            443,
            &policy,
            &[]
        ));
        assert!(!is_host_allowed_with_ports(
            "sub.api.github.com",
            443,
            &policy,
            &[]
        ));
    }

    #[test]
    fn blocked_localhost_ports_override_allow_localhost_and_allowlist() {
        let policy = EgressPolicy {
            allowlist_hosts: vec!["127.0.0.1".to_owned(), "localhost".to_owned()],
            allow_localhost: true,
            ..EgressPolicy::default()
        };
        let blocked = [8000, 11434];
        for host in [
            "127.0.0.1",
            "localhost",
            "::1",
            "::ffff:127.0.0.1",
            "127.0.0.2",
        ] {
            assert!(
                !is_host_allowed_with_ports(host, 8000, &policy, &blocked),
                "expected {host}:8000 to be blocked"
            );
        }
        assert!(is_host_allowed_with_ports(
            "127.0.0.1",
            9999,
            &policy,
            &blocked
        ));
    }

    #[tokio::test]
    async fn proxy_rejects_excessive_header_count_and_bytes() {
        let proxy = EgressProxy::start(EgressPolicy {
            allowlist_hosts: vec![],
            allow_localhost: true,
            ..EgressPolicy::default()
        })
        .await
        .expect("start proxy");
        let addr = proxy
            .proxy_url()
            .strip_prefix("http://")
            .expect("http prefix")
            .to_owned();

        // Exceed header count limit (65 headers > 64)
        let mut req_many = String::from("GET http://127.0.0.1:80/ HTTP/1.1\r\n");
        for i in 0..=MAX_HEADER_COUNT {
            req_many.push_str(&format!("X-H-{i}: v\r\n"));
        }
        req_many.push_str("\r\n");
        let mut conn = TcpStream::connect(&addr).await.expect("connect");
        conn.write_all(req_many.as_bytes()).await.expect("write");
        let mut buf = vec![0u8; 512];
        let n = conn.read(&mut buf).await.expect("read");
        assert!(String::from_utf8_lossy(&buf[..n]).contains("431"));

        // Exceed header byte limit (> 16 KiB)
        let big_val = "a".repeat(MAX_HEADER_BYTES + 16);
        let req_big = format!("GET http://127.0.0.1:80/ HTTP/1.1\r\nX-Big: {big_val}\r\n\r\n");
        let mut conn2 = TcpStream::connect(&addr).await.expect("connect2");
        conn2.write_all(req_big.as_bytes()).await.expect("write2");
        let n2 = conn2.read(&mut buf).await.expect("read2");
        assert!(String::from_utf8_lossy(&buf[..n2]).contains("431"));
    }

    #[tokio::test]
    async fn proxy_blocks_localhost_admin_port_over_connect_and_http() {
        let proxy = EgressProxy::start_with_blocked_ports(
            EgressPolicy {
                allowlist_hosts: vec![],
                allow_localhost: true,
                ..EgressPolicy::default()
            },
            vec![18080],
        )
        .await
        .expect("start proxy");
        let addr = proxy
            .proxy_url()
            .strip_prefix("http://")
            .expect("http prefix")
            .to_owned();

        let mut buf = vec![0u8; 512];
        let mut conn = TcpStream::connect(&addr).await.expect("connect");
        conn.write_all(b"CONNECT 127.0.0.1:18080 HTTP/1.1\r\nHost: 127.0.0.1:18080\r\n\r\n")
            .await
            .expect("write");
        let n = conn.read(&mut buf).await.expect("read");
        assert!(String::from_utf8_lossy(&buf[..n]).contains("403 Forbidden"));

        let mut conn2 = TcpStream::connect(&addr).await.expect("connect2");
        conn2
            .write_all(
                b"POST http://localhost:18080/unload HTTP/1.1\r\nHost: localhost:18080\r\n\r\n",
            )
            .await
            .expect("write2");
        let n2 = conn2.read(&mut buf).await.expect("read2");
        assert!(String::from_utf8_lossy(&buf[..n2]).contains("403 Forbidden"));
        assert_eq!(proxy.blocked_count(), 2);
    }
}
