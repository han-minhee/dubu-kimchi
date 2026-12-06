use std::net::SocketAddr;
use std::sync::{Arc, Mutex};

use anyhow::Result;
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::oneshot;

use crate::config::EgressPolicy;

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
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let events = Arc::new(Mutex::new(Vec::new()));
        let events_clone = Arc::clone(&events);
        let (shutdown_tx, mut shutdown_rx) = oneshot::channel::<()>();

        tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = &mut shutdown_rx => break,
                    accept_res = listener.accept() => {
                        let Ok((stream, _)) = accept_res else { break };
                        let pol = policy.clone();
                        let ev = Arc::clone(&events_clone);
                        tokio::spawn(async move {
                            let _ = handle_proxy_conn(stream, pol, ev).await;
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

async fn handle_proxy_conn(
    stream: TcpStream,
    policy: EgressPolicy,
    events: Arc<Mutex<Vec<EgressEvent>>>,
) -> Result<()> {
    let mut reader = BufReader::new(stream);
    let mut request_line = String::new();
    let n = reader.read_line(&mut request_line).await?;
    if n == 0 {
        return Ok(());
    }

    let parts: Vec<&str> = request_line.split_whitespace().collect();
    if parts.len() < 2 {
        return Ok(());
    }
    let method = parts[0];
    let target = parts[1];

    let mut headers = Vec::new();
    loop {
        let mut line = String::new();
        let read = reader.read_line(&mut line).await?;
        if read == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        headers.push(line);
    }

    let (host, port) = parse_host_port(method, target, &headers);
    let allowed = is_host_allowed(&host, &policy);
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
        let body = b"Blocked by dubu-kimchi egress policy\n";
        let resp = format!(
            "HTTP/1.1 403 Forbidden\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        client.write_all(resp.as_bytes()).await?;
        client.write_all(body).await?;
        client.shutdown().await?;
        return Ok(());
    }

    let mut upstream = TcpStream::connect((host.as_str(), port)).await?;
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

fn is_host_allowed(host: &str, policy: &EgressPolicy) -> bool {
    let h = host.trim().to_ascii_lowercase();
    if policy.allow_localhost && matches!(h.as_str(), "127.0.0.1" | "localhost" | "::1") {
        return true;
    }
    policy
        .allowlist_hosts
        .iter()
        .any(|allowed| allowed.trim().eq_ignore_ascii_case(&h))
}
