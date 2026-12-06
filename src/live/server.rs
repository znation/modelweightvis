//! Localhost HTTP server for the live view, on the standard library: serves the
//! rendered viewer with `overlay.js` injected, the session metadata, a
//! Server-Sent Events frame stream, and accepts prompts and playback controls.
//! One thread per connection; bound to 127.0.0.1, or with `--live-public`
//! to every interface for a hosted Space (see [`Public`]).

use std::io::{self, Read, Seek, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::collections::VecDeque;
use std::time::{Duration, Instant};

use serde::Deserialize;

pub const OVERLAY_JS: &str = include_str!("overlay.js");
const OVERLAY_TAG: &str = r#"<script src="live/overlay.js"></script>"#;
const MAX_HEADER: usize = 16 * 1024;
const MAX_BODY: usize = 1 << 20;
/// Bins frames a slow client may lag behind before frames are dropped for it.
const CLIENT_QUEUE: usize = 32;
/// The one event a slow client may miss: a step's bins. Everything else
/// (text, prompts, status, pace) is small and always delivered.
const DROPPABLE: &str = "frame";
const PING_EVERY: Duration = Duration::from_secs(15);
/// Slowest and fastest pace a viewer may set, in steps per second.
const MIN_RATE: f64 = 0.1;
const MAX_RATE: f64 = 1000.0;
/// Events whose latest copy is replayed to viewers that connect later.
const REPLAYED: [&str; 3] = ["status", "pace", "queue"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Score each next token of the given text.
    Read,
    /// Generate a reply to the given prompt.
    Generate,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Prompt {
    pub mode: Mode,
    pub text: String,
    /// Generate with the model's thinking on (where it has a switch).
    pub thinking: bool,
    /// From [`Pace::new_prompt`]: the prompt runs while it is the latest.
    pub epoch: u64,
    /// Its place in a public server's queue (see [`Public`]); 0 locally.
    pub id: u64,
}

/// A public server's prompt queue. Every visitor watches the one stream, so
/// prompts wait their turn instead of replacing the one running, with
/// limits: one waiting prompt per visitor (by client address), a length
/// cap, and a queue cap. Pacing is each viewer's own (in `overlay.js`).
pub struct Public {
    pub max_chars: usize,
    pub max_queue: usize,
    queue: Mutex<PublicQueue>,
}

#[derive(Default)]
struct PublicQueue {
    next_id: u64,
    /// Waiting prompts, oldest first: id and client.
    waiting: VecDeque<(u64, String)>,
}

impl Public {
    pub fn new(max_chars: usize, max_queue: usize) -> Self {
        Self {
            max_chars,
            max_queue,
            queue: Mutex::default(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, PublicQueue> {
        self.queue.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Queue a prompt from `client`: its id and the prompts ahead of it, or
    /// why it is refused.
    fn enqueue(&self, client: &str, text: &str) -> Result<(u64, usize), (u16, &'static str)> {
        if text.chars().count() > self.max_chars {
            return Err((413, "prompt too long"));
        }
        let mut q = self.lock();
        if q.waiting.iter().any(|(_, c)| c == client) {
            return Err((429, "you already have a prompt waiting"));
        }
        if q.waiting.len() >= self.max_queue {
            return Err((503, "the queue is full; try again later"));
        }
        q.next_id += 1;
        let id = q.next_id;
        q.waiting.push_back((id, client.to_string()));
        Ok((id, q.waiting.len() - 1))
    }

    /// The model loop took prompt `id`: it leaves the queue.
    pub fn started(&self, id: u64, hub: &Hub) {
        let mut q = self.lock();
        q.waiting.retain(|&(i, _)| i != id);
        hub.publish("queue", &self.queue_json(&q));
    }

    fn queue_json(&self, q: &PublicQueue) -> serde_json::Value {
        let ids: Vec<u64> = q.waiting.iter().map(|&(i, _)| i).collect();
        serde_json::json!({ "waiting": ids })
    }
}

type Event = Arc<Vec<u8>>;

/// A queued event; `droppable` ones count against the client's frame budget.
struct Msg {
    event: Event,
    droppable: bool,
}

struct Client {
    tx: Sender<Msg>,
    /// Droppable events queued for this client and not yet written.
    queued: Arc<AtomicUsize>,
}

/// Fan-out of SSE events to every connected viewer.
#[derive(Default)]
pub struct Hub {
    /// Clients, and the latest event of each [`REPLAYED`] name.
    inner: Mutex<(Vec<Client>, [Option<Event>; REPLAYED.len()])>,
}

/// One viewer's side of the [`Hub`].
struct Subscription {
    rx: Receiver<Msg>,
    queued: Arc<AtomicUsize>,
}

impl Hub {
    /// Send `event: <name>` with JSON `data` to every client; the latest
    /// [`REPLAYED`] events are replayed to clients that connect later. A
    /// [`DROPPABLE`] event is skipped for a client already [`CLIENT_QUEUE`]
    /// such events behind.
    pub fn publish(&self, name: &str, data: &serde_json::Value) {
        let event: Event = Arc::new(format!("event: {name}\ndata: {data}\n\n").into_bytes());
        let droppable = name == DROPPABLE;
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = REPLAYED.iter().position(|&r| r == name) {
            inner.1[i] = Some(event.clone());
        }
        inner.0.retain(|c| {
            if droppable {
                if c.queued.load(Ordering::Acquire) >= CLIENT_QUEUE {
                    return true; // behind: skip this frame, keep the client
                }
                c.queued.fetch_add(1, Ordering::AcqRel);
            }
            let msg = Msg {
                event: event.clone(),
                droppable,
            };
            c.tx.send(msg).is_ok()
        });
    }

    fn subscribe(&self) -> (Subscription, Vec<Event>) {
        let (tx, rx) = mpsc::channel();
        let queued = Arc::new(AtomicUsize::new(0));
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.0.push(Client {
            tx,
            queued: queued.clone(),
        });
        let replay = inner.1.iter().flatten().cloned().collect();
        (Subscription { rx, queued }, replay)
    }
}

impl Subscription {
    /// The next event, or `None` after `timeout` (`Err` once the hub is gone).
    fn next(&self, timeout: Duration) -> Result<Option<Event>, ()> {
        match self.rx.recv_timeout(timeout) {
            Ok(m) => {
                if m.droppable {
                    self.queued.fetch_sub(1, Ordering::AcqRel);
                }
                Ok(Some(m.event))
            }
            Err(RecvTimeoutError::Timeout) => Ok(None),
            Err(RecvTimeoutError::Disconnected) => Err(()),
        }
    }
}

/// Playback set from the viewer (steps per second, pause, single steps), and
/// which prompt is current: a new prompt replaces the one running.
#[derive(Default)]
pub struct Pace {
    state: Mutex<PaceState>,
    wake: Condvar,
}

#[derive(Default)]
struct PaceState {
    /// Steps per second; 0 runs as fast as the model can.
    rate: f64,
    paused: bool,
    /// Single steps requested while paused.
    steps: u32,
    /// Prompts received so far.
    epoch: u64,
}

impl Pace {
    fn lock(&self) -> MutexGuard<'_, PaceState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Register a new prompt, ending the one running; returns its epoch.
    pub fn new_prompt(&self) -> u64 {
        let mut s = self.lock();
        s.epoch += 1;
        s.steps = 0;
        self.wake.notify_all();
        s.epoch
    }

    /// The current prompt epoch (a public server's prompts share it: they
    /// queue rather than replace each other).
    pub fn epoch(&self) -> u64 {
        self.lock().epoch
    }

    pub fn is_current(&self, epoch: u64) -> bool {
        self.lock().epoch == epoch
    }

    /// Block until the next step of prompt `epoch` may start (`last`: when
    /// the previous one did). `false` once a newer prompt has arrived.
    pub fn wait(&self, epoch: u64, last: &mut Option<Instant>) -> bool {
        let mut s = self.lock();
        loop {
            if s.epoch != epoch {
                return false;
            }
            if s.paused {
                if s.steps == 0 {
                    s = self.wake.wait(s).unwrap_or_else(|e| e.into_inner());
                    continue;
                }
                s.steps -= 1;
            } else if let (true, Some(prev)) = (s.rate > 0.0, *last) {
                // `apply` keeps the rate in [MIN_RATE, MAX_RATE]: at most 10 s.
                let due = prev
                    .checked_add(Duration::from_secs_f64(1.0 / s.rate))
                    .unwrap_or(prev);
                let now = Instant::now();
                if now < due {
                    s = self
                        .wake
                        .wait_timeout(s, due - now)
                        .unwrap_or_else(|e| e.into_inner())
                        .0;
                    continue;
                }
            }
            *last = Some(Instant::now());
            return true;
        }
    }

    /// Apply a viewer's request; returns the new settings as JSON.
    fn apply(&self, req: &PaceBody) -> serde_json::Value {
        let mut s = self.lock();
        if let Some(r) = req.rate {
            // Zero (or anything not positive) runs at full speed.
            s.rate = if r > 0.0 && r.is_finite() {
                r.clamp(MIN_RATE, MAX_RATE)
            } else {
                0.0
            };
        }
        if let Some(p) = req.paused {
            s.paused = p;
            s.steps = 0;
        }
        if req.step && s.paused {
            s.steps += 1;
        }
        self.wake.notify_all();
        serde_json::json!({"rate": s.rate, "paused": s.paused})
    }
}

/// State shared by the server threads and the model loop.
pub struct Shared {
    /// Canonicalized viewer directory (a `modelweightvis --out` render).
    pub viewer: PathBuf,
    pub hub: Hub,
    /// Session metadata JSON; `None` (HTTP 503) until loading and calibration finish.
    pub meta: Mutex<Option<Arc<Vec<u8>>>>,
    pub prompts: Mutex<Sender<Prompt>>,
    pub pace: Pace,
    /// Set for `--live-public`.
    pub public: Option<Public>,
}

/// Accept connections forever, one thread each.
pub fn serve(listener: TcpListener, shared: Arc<Shared>) {
    for conn in listener.incoming().flatten() {
        let shared = shared.clone();
        std::thread::spawn(move || {
            if let Err(e) = handle(conn, &shared) {
                log::debug!("live: connection ended: {e}");
            }
        });
    }
}

struct Request {
    method: String,
    path: String,
    /// Header names lowercased.
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl Request {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    }
}

/// Why a request from a page other than the viewer is refused, if it is:
/// another site's page must not drive the model (cross-site POSTs), and a
/// DNS-rebound hostname must not read the stream. `Host` must name this
/// server; a POST must also come from its own origin, as JSON (which makes a
/// browser ask first for any cross-origin request, and this server never
/// agrees).
///
/// A public server answers to any `Host` (it sits behind the Space's
/// proxy), and a POST's `Origin` must name that same host.
fn refuse_foreign(req: &Request, port: u16, public: bool) -> Option<(u16, &'static [u8])> {
    let ours = |authority: &str| {
        ["127.0.0.1", "localhost"]
            .iter()
            .any(|h| authority == format!("{h}:{port}") || (port == 80 && authority == *h))
    };
    if !public && req.header("host").is_some_and(|h| !ours(h)) {
        return Some((403, b"unknown Host"));
    }
    if req.method != "POST" {
        return None;
    }
    let same_origin = |o: &str| {
        let authority = o
            .strip_prefix("http://")
            .or_else(|| o.strip_prefix("https://").filter(|_| public));
        authority.is_some_and(|a| {
            if public {
                req.header("host") == Some(a)
            } else {
                ours(a)
            }
        })
    };
    if req.header("origin").is_some_and(|o| !same_origin(o)) {
        return Some((403, b"cross-origin request"));
    }
    let json = req.header("content-type").is_some_and(|t| {
        t.split(';')
            .next()
            .is_some_and(|m| m.trim().eq_ignore_ascii_case("application/json"))
    });
    (!json).then_some((415, b"expected Content-Type: application/json"))
}

fn handle(mut s: TcpStream, sh: &Shared) -> io::Result<()> {
    s.set_read_timeout(Some(Duration::from_secs(10)))?;
    let port = s.local_addr()?.port();
    let peer = s.peer_addr()?.ip().to_string();
    let req = match read_request(&mut s) {
        Ok(Some(r)) => r,
        Ok(None) => return respond(&mut s, 413, "text/plain", b"request too large"),
        Err(e) => return Err(e),
    };
    if let Some((code, why)) = refuse_foreign(&req, port, sh.public.is_some()) {
        return respond(&mut s, code, "text/plain", why);
    }
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/" | "/index.html") => match std::fs::read_to_string(sh.viewer.join("index.html"))
        {
            Ok(html) => respond(
                &mut s,
                200,
                "text/html; charset=utf-8",
                inject_overlay(&html).as_bytes(),
            ),
            Err(_) => respond(&mut s, 404, "text/plain", b"no index.html"),
        },
        ("GET", "/live/overlay.js") => {
            respond(&mut s, 200, "application/javascript", OVERLAY_JS.as_bytes())
        }
        ("GET", "/live/meta") => {
            let meta = sh.meta.lock().unwrap_or_else(|e| e.into_inner()).clone();
            match meta {
                Some(m) => respond(&mut s, 200, "application/json", &m),
                None => respond(&mut s, 503, "application/json", br#"{"error":"not ready"}"#),
            }
        }
        ("GET", "/live/stream") => {
            let gzip = sh.public.is_some()
                && req
                    .header("accept-encoding")
                    .is_some_and(|a| a.split(',').any(|e| e.trim().starts_with("gzip")));
            stream(s, &sh.hub, gzip)
        }
        ("POST", "/live/prompt") if sh.public.is_some() => match parse_prompt(&req.body) {
            Some((mode, text, thinking)) => {
                let public = sh.public.as_ref().expect("public");
                // Behind the Space's proxy, the visitor is the first forwarded address.
                let client = req
                    .header("x-forwarded-for")
                    .and_then(|f| f.split(',').next())
                    .map_or(peer, |c| c.trim().to_string());
                let prompts = sh.prompts.lock().unwrap_or_else(|e| e.into_inner());
                match public.enqueue(&client, &text) {
                    Ok((id, ahead)) => {
                        let epoch = sh.pace.epoch();
                        let sent = prompts
                            .send(Prompt {
                                mode,
                                text,
                                thinking,
                                epoch,
                                id,
                            })
                            .is_ok();
                        drop(prompts);
                        sh.hub.publish("queue", &public.queue_json(&public.lock()));
                        if sent {
                            let body = serde_json::json!({"queued": true, "id": id, "ahead": ahead});
                            respond(&mut s, 202, "application/json", body.to_string().as_bytes())
                        } else {
                            respond(&mut s, 503, "application/json", br#"{"error":"model loop stopped"}"#)
                        }
                    }
                    Err((code, why)) => {
                        let body = serde_json::json!({ "error": why });
                        respond(&mut s, code, "application/json", body.to_string().as_bytes())
                    }
                }
            }
            None => respond(&mut s, 400, "text/plain", b"expected {\"text\": non-empty}"),
        },
        ("POST", "/live/pace") if sh.public.is_some() => respond(
            &mut s,
            403,
            "text/plain",
            b"every viewer of a public server paces its own view",
        ),
        ("POST", "/live/prompt") => match parse_prompt(&req.body) {
            Some((mode, text, thinking)) => {
                let prompts = sh.prompts.lock().unwrap_or_else(|e| e.into_inner());
                // Under the lock, so prompts queue in epoch order.
                let epoch = sh.pace.new_prompt();
                let sent = prompts
                    .send(Prompt {
                        mode,
                        text,
                        thinking,
                        epoch,
                        id: 0,
                    })
                    .is_ok();
                let (code, body): (u16, &[u8]) = if sent {
                    (202, br#"{"queued":true}"#)
                } else {
                    (503, br#"{"error":"model loop stopped"}"#)
                };
                respond(&mut s, code, "application/json", body)
            }
            None => respond(
                &mut s,
                400,
                "text/plain",
                b"expected {\"text\": non-empty, \"mode\": \"read\"|\"generate\"}",
            ),
        },
        ("POST", "/live/pace") => match serde_json::from_slice::<PaceBody>(&req.body) {
            Ok(body) => {
                let state = sh.pace.apply(&body);
                sh.hub.publish("pace", &state);
                respond(
                    &mut s,
                    200,
                    "application/json",
                    state.to_string().as_bytes(),
                )
            }
            Err(_) => respond(
                &mut s,
                400,
                "text/plain",
                b"expected {\"rate\"?: steps per second, \"paused\"?: bool, \"step\"?: bool}",
            ),
        },
        ("GET", path) => match static_path(&sh.viewer, path) {
            Some(file) => serve_file(&mut s, &file, req.header("range")),
            None => respond(&mut s, 404, "text/plain", b"not found"),
        },
        _ => respond(&mut s, 405, "text/plain", b"method not allowed"),
    }
}

/// Read one request. `Ok(None)` when headers or body exceed the limits.
fn read_request(s: &mut TcpStream) -> io::Result<Option<Request>> {
    let mut buf = Vec::with_capacity(1024);
    let mut chunk = [0u8; 4096];
    let header_end = loop {
        if let Some(i) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break i + 4;
        }
        if buf.len() > MAX_HEADER {
            return Ok(None);
        }
        let n = s.read(&mut chunk)?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "closed before headers ended",
            ));
        }
        buf.extend_from_slice(&chunk[..n]);
    };
    let head = String::from_utf8_lossy(&buf[..header_end]).into_owned();
    let mut lines = head.split("\r\n");
    let mut first = lines.next().unwrap_or("").split(' ');
    let method = first.next().unwrap_or("").to_string();
    let target = first.next().unwrap_or("/");
    let path = target.split(['?', '#']).next().unwrap_or("/").to_string();
    let headers: Vec<(String, String)> = lines
        .filter_map(|l| l.split_once(':'))
        .map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_string()))
        .collect();
    let len = headers
        .iter()
        .find(|(k, _)| k == "content-length")
        .and_then(|(_, v)| v.parse::<usize>().ok())
        .unwrap_or(0);
    if len > MAX_BODY {
        return Ok(None);
    }
    let mut body = buf[header_end..].to_vec();
    body.truncate(len);
    if body.len() < len {
        let start = body.len();
        body.resize(len, 0);
        s.read_exact(&mut body[start..])?;
    }
    Ok(Some(Request {
        method,
        path,
        headers,
        body,
    }))
}

fn respond(s: &mut TcpStream, code: u16, ctype: &str, body: &[u8]) -> io::Result<()> {
    let reason = match code {
        200 => "OK",
        202 => "Accepted",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        413 => "Payload Too Large",
        415 => "Unsupported Media Type",
        _ => "Service Unavailable",
    };
    let head = format!(
        "HTTP/1.1 {code} {reason}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        body.len()
    );
    s.write_all(head.as_bytes())?;
    s.write_all(body)?;
    s.flush()
}

/// Send `file`, or the single byte range a `Range: bytes=a-b` header asks for
/// (206; the 3D viewer streams its bricks this way), copied in chunks rather
/// than read whole: a 3D viewer's brick pool can be gigabytes.
fn serve_file(s: &mut TcpStream, file: &Path, range: Option<&str>) -> io::Result<()> {
    let Ok(mut f) = std::fs::File::open(file) else {
        return respond(s, 404, "text/plain", b"not found");
    };
    let size = f.metadata()?.len();
    let (code, start, len) = match range.map(|r| byte_range(r, size)) {
        None | Some(Ok(None)) => (200, 0, size),
        Some(Ok(Some((a, b)))) => (206, a, b - a + 1),
        Some(Err(())) => {
            let head = format!(
                "HTTP/1.1 416 Range Not Satisfiable\r\nContent-Range: bytes */{size}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            );
            return s.write_all(head.as_bytes());
        }
    };
    let mut head = format!(
        "HTTP/1.1 {code} {}\r\nContent-Type: {}\r\nContent-Length: {len}\r\nAccept-Ranges: bytes\r\nCache-Control: no-store\r\nConnection: close\r\n",
        if code == 206 { "Partial Content" } else { "OK" },
        content_type(file),
    );
    if code == 206 {
        head += &format!(
            "Content-Range: bytes {start}-{}/{size}\r\n",
            start + len - 1
        );
    }
    head += "\r\n";
    s.write_all(head.as_bytes())?;
    f.seek(io::SeekFrom::Start(start))?;
    io::copy(&mut f.take(len), s)?;
    s.flush()
}

/// The inclusive byte range a single-range `Range` header asks of a `size`-byte
/// file, clamped to the file: `Ok(None)` for a header this server ignores
/// (sending the whole file), `Err` when the range starts past the end.
fn byte_range(header: &str, size: u64) -> Result<Option<(u64, u64)>, ()> {
    let Some(spec) = header.trim().strip_prefix("bytes=") else {
        return Ok(None);
    };
    let Some((a, b)) = spec.split_once('-').filter(|_| !spec.contains(',')) else {
        return Ok(None);
    };
    let (a, b) = (a.trim(), b.trim());
    let range = match (a.parse::<u64>(), b.parse::<u64>()) {
        (Ok(a), Ok(b)) if a <= b => (a, b.min(size.saturating_sub(1))),
        (Ok(a), Err(_)) if b.is_empty() => (a, size.saturating_sub(1)),
        // A suffix: the last `b` bytes.
        (Err(_), Ok(n)) if a.is_empty() && n > 0 => {
            (size.saturating_sub(n), size.saturating_sub(1))
        }
        _ => return Ok(None),
    };
    if range.0 >= size {
        return Err(());
    }
    Ok(Some(range))
}

/// Relay events to one viewer; gzipped (flushed per event) when `gzip`:
/// a public server's remote viewers, whose bins compress well.
fn stream(mut s: TcpStream, hub: &Hub, gzip: bool) -> io::Result<()> {
    let enc = if gzip { "Content-Encoding: gzip\r\n" } else { "" };
    write!(s, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-store\r\n{enc}Connection: keep-alive\r\n\r\n")?;
    if gzip {
        let z = flate2::write::GzEncoder::new(s, flate2::Compression::fast());
        return relay(z, hub);
    }
    relay(s, hub)
}

fn relay(mut s: impl Write, hub: &Hub) -> io::Result<()> {
    let (sub, replay) = hub.subscribe();
    for ev in replay {
        s.write_all(&ev)?;
    }
    s.flush()?;
    loop {
        match sub.next(PING_EVERY) {
            Ok(Some(ev)) => s.write_all(&ev)?,
            Ok(None) => s.write_all(b": ping\n\n")?,
            Err(()) => return Ok(()),
        }
        s.flush()?;
    }
}

#[derive(Deserialize)]
struct PromptBody {
    text: String,
    #[serde(default)]
    mode: Option<String>,
    #[serde(default)]
    thinking: bool,
}

#[derive(Deserialize)]
struct PaceBody {
    #[serde(default)]
    rate: Option<f64>,
    #[serde(default)]
    paused: Option<bool>,
    #[serde(default)]
    step: bool,
}

fn parse_prompt(body: &[u8]) -> Option<(Mode, String, bool)> {
    let b: PromptBody = serde_json::from_slice(body).ok()?;
    if b.text.trim().is_empty() {
        return None;
    }
    let mode = if b.mode.as_deref() == Some("read") {
        Mode::Read
    } else {
        Mode::Generate
    };
    Some((mode, b.text, b.thinking))
}

/// Insert the overlay script before `</body>` (idempotent).
pub fn inject_overlay(html: &str) -> String {
    if html.contains(OVERLAY_TAG) {
        return html.to_string();
    }
    match html.rfind("</body>") {
        Some(i) => format!("{}{OVERLAY_TAG}\n{}", &html[..i], &html[i..]),
        None => format!("{html}\n{OVERLAY_TAG}\n"),
    }
}

/// Map a URL path to a file under `root` (already canonical), refusing
/// anything that would leave it (`..`, absolute paths, symlinks out).
fn static_path(root: &Path, url_path: &str) -> Option<PathBuf> {
    let rel = percent_decode(url_path.trim_start_matches('/'))?;
    let rel = Path::new(&rel);
    if !rel.components().all(|c| matches!(c, Component::Normal(_))) {
        return None;
    }
    let file = root.join(rel).canonicalize().ok()?;
    (file.starts_with(root) && file.is_file()).then_some(file)
}

fn percent_decode(s: &str) -> Option<String> {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' {
            let hex = std::str::from_utf8(b.get(i + 1..i + 3)?).ok()?;
            out.push(u8::from_str_radix(hex, 16).ok()?);
            i += 3;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

fn content_type(p: &Path) -> &'static str {
    match p.extension().and_then(|e| e.to_str()).unwrap_or("") {
        "html" => "text/html; charset=utf-8",
        "js" | "mjs" => "application/javascript",
        "json" => "application/json",
        "css" => "text/css",
        "png" => "image/png",
        "webp" => "image/webp",
        "jpg" | "jpeg" => "image/jpeg",
        "svg" => "image/svg+xml",
        "wasm" => "application/wasm",
        "txt" | "md" => "text/plain; charset=utf-8",
        _ => "application/octet-stream",
    }
}

#[cfg(test)]
mod tests {
    use std::io::BufRead;

    use super::*;

    fn start(viewer: &Path) -> (u16, Arc<Shared>, Receiver<Prompt>) {
        start_with(viewer, None)
    }

    fn start_with(viewer: &Path, public: Option<Public>) -> (u16, Arc<Shared>, Receiver<Prompt>) {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let (tx, rx) = mpsc::channel();
        let shared = Arc::new(Shared {
            viewer: viewer.canonicalize().unwrap(),
            hub: Hub::default(),
            meta: Mutex::new(None),
            prompts: Mutex::new(tx),
            pace: Pace::default(),
            public,
        });
        let sh = shared.clone();
        std::thread::spawn(move || serve(listener, sh));
        (port, shared, rx)
    }

    fn request(port: u16, raw: &str) -> (u16, String) {
        let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
        s.write_all(raw.as_bytes()).unwrap();
        let mut out = String::new();
        s.read_to_string(&mut out).unwrap();
        let code = out
            .split(' ')
            .nth(1)
            .and_then(|c| c.parse().ok())
            .unwrap_or(0);
        let body = out
            .split_once("\r\n\r\n")
            .map(|(_, b)| b.to_string())
            .unwrap_or_default();
        (code, body)
    }

    #[test]
    fn byte_ranges_parse_clamp_and_refuse_past_the_end() {
        assert_eq!(byte_range("bytes=2-5", 10), Ok(Some((2, 5))));
        assert_eq!(
            byte_range("bytes=8-99", 10),
            Ok(Some((8, 9))),
            "clamped at EOF"
        );
        assert_eq!(byte_range("bytes=7-", 10), Ok(Some((7, 9))));
        assert_eq!(byte_range("bytes=-3", 10), Ok(Some((7, 9))));
        assert_eq!(byte_range("bytes=10-12", 10), Err(()));
        for ignored in [
            "items=1-2",
            "bytes=1-2,4-5",
            "bytes=5-2",
            "bytes=x-y",
            "bytes=-0",
        ] {
            assert_eq!(byte_range(ignored, 10), Ok(None), "{ignored}");
        }
    }

    #[test]
    fn serves_a_byte_range_of_a_viewer_file() {
        let viewer = tempfile::tempdir().unwrap();
        std::fs::write(viewer.path().join("index.html"), "<body></body>").unwrap();
        std::fs::write(viewer.path().join("bricks.bin"), b"0123456789").unwrap();
        let (port, _, _) = start(viewer.path());
        let get = |range: &str| request(port, &format!("GET /bricks.bin HTTP/1.1\r\n{range}\r\n"));
        assert_eq!(get("Range: bytes=2-5\r\n"), (206, "2345".into()));
        assert_eq!(get("Range: bytes=8-100\r\n"), (206, "89".into()));
        assert_eq!(get(""), (200, "0123456789".into()));
        assert_eq!(get("Range: bytes=20-30\r\n").0, 416);
    }

    #[test]
    fn injection_is_idempotent_and_lands_before_body_end() {
        let once = inject_overlay("<html><body><div></div></body></html>");
        assert!(once.ends_with(&format!("{OVERLAY_TAG}\n</body></html>")));
        assert_eq!(inject_overlay(&once), once);
        assert!(inject_overlay("<p>no body tag</p>").contains(OVERLAY_TAG));
    }

    #[test]
    fn serves_viewer_meta_prompts_and_refuses_escapes() {
        let root = tempfile::tempdir().unwrap();
        let viewer = root.path().join("viewer");
        std::fs::create_dir_all(viewer.join("tiles")).unwrap();
        std::fs::write(viewer.join("index.html"), "<body></body>").unwrap();
        std::fs::write(viewer.join("tiles/a b.png"), [1u8, 2, 3]).unwrap();
        std::fs::write(root.path().join("secret.txt"), "no").unwrap();
        let (port, shared, prompts) = start(&viewer);

        let (code, body) = request(
            port,
            &format!("GET / HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\r\n"),
        );
        assert_eq!((code, body.contains(OVERLAY_TAG)), (200, true));
        assert_eq!(
            request(port, "GET /tiles/a%20b.png?v=1 HTTP/1.1\r\n\r\n").0,
            200
        );
        for escape in [
            "/../secret.txt",
            "/%2e%2e/secret.txt",
            "/tiles/../../secret.txt",
        ] {
            assert_eq!(
                request(port, &format!("GET {escape} HTTP/1.1\r\n\r\n")).0,
                404,
                "{escape}"
            );
        }
        assert_eq!(request(port, "GET /live/meta HTTP/1.1\r\n\r\n").0, 503);
        *shared.meta.lock().unwrap() = Some(Arc::new(br#"{"ok":1}"#.to_vec()));
        assert_eq!(
            request(port, "GET /live/meta HTTP/1.1\r\n\r\n"),
            (200, r#"{"ok":1}"#.into())
        );

        let body = r#"{"text":"hi there","mode":"read"}"#;
        let post = format!(
            "POST /live/prompt HTTP/1.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        assert_eq!(request(port, &post).0, 202);
        assert_eq!(
            prompts.recv().unwrap(),
            Prompt {
                mode: Mode::Read,
                text: "hi there".into(),
                thinking: false,
                epoch: 1,
                id: 0,
            }
        );
        let empty = r#"{"text":"  "}"#;
        let post = format!(
            "POST /live/prompt HTTP/1.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{empty}",
            empty.len()
        );
        assert_eq!(request(port, &post).0, 400);
        let huge = format!(
            "POST /live/prompt HTTP/1.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
            MAX_BODY + 1
        );
        assert_eq!(request(port, &huge).0, 413);

        let pace = |body: &str| {
            request(
                port,
                &format!(
                    "POST /live/pace HTTP/1.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                    body.len()
                ),
            )
        };
        let (code, body) = pace(r#"{"rate":8,"paused":true}"#);
        assert_eq!(code, 200);
        let state: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(state, serde_json::json!({"rate": 8.0, "paused": true}));
        assert_eq!(pace(r#"{"rate":"fast"}"#).0, 400);
        // Too slow to wait out safely: the slowest pace instead. Not
        // positive: full speed.
        let rate = |body: &str| {
            serde_json::from_str::<serde_json::Value>(&pace(body).1).unwrap()["rate"].clone()
        };
        assert_eq!(rate(r#"{"rate":1e-300}"#), serde_json::json!(MIN_RATE));
        assert_eq!(rate(r#"{"rate":-3}"#), serde_json::json!(0.0));
        assert_eq!(rate(r#"{"rate":1e9}"#), serde_json::json!(MAX_RATE));
    }

    #[test]
    fn refuses_requests_from_other_sites() {
        let root = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("index.html"), "<body></body>").unwrap();
        let (port, _shared, prompts) = start(root.path());
        let get = |host: &str| request(port, &format!("GET / HTTP/1.1\r\nHost: {host}\r\n\r\n")).0;
        assert_eq!(get(&format!("localhost:{port}")), 200);
        assert_eq!(get(&format!("attacker.example:{port}")), 403);
        assert_eq!(get("127.0.0.1"), 403);

        let body = r#"{"text":"hi","mode":"read"}"#;
        let post = |headers: &str| {
            request(
                port,
                &format!(
                    "POST /live/prompt HTTP/1.1\r\n{headers}Content-Length: {}\r\n\r\n{body}",
                    body.len()
                ),
            )
            .0
        };
        let json = "Content-Type: application/json\r\n";
        assert_eq!(
            post(&format!("{json}Origin: http://attacker.example\r\n")),
            403
        );
        assert_eq!(post("Content-Type: text/plain\r\n"), 415);
        assert_eq!(post(""), 415);
        assert!(prompts.try_recv().is_err(), "a refused prompt was queued");
        assert_eq!(
            post(&format!("{json}Origin: http://localhost:{port}\r\n")),
            202
        );
        assert_eq!(prompts.recv().unwrap().text, "hi");
    }

    #[test]
    fn a_public_server_queues_prompts_with_limits_and_same_origin_posts() {
        let root = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("index.html"), "<body></body>").unwrap();
        let (port, shared, prompts) = start_with(root.path(), Some(Public::new(20, 2)));
        let space = "you-live.hf.space";
        // Any Host: the Space's proxy names it.
        let get = request(port, &format!("GET / HTTP/1.1\r\nHost: {space}\r\n\r\n")).0;
        assert_eq!(get, 200);
        let post = |path: &str, origin: &str, client: &str, body: &str| {
            request(
                port,
                &format!(
                    "POST {path} HTTP/1.1\r\nHost: {space}\r\nOrigin: {origin}\r\nX-Forwarded-For: {client}, 10.0.0.1\r\n\
                     Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                    body.len()
                ),
            )
        };
        let ours = format!("https://{space}");
        let hi = r#"{"text":"hi"}"#;
        assert_eq!(post("/live/prompt", "https://attacker.example", "1.1.1.1", hi).0, 403);
        assert_eq!(post("/live/prompt", &format!("http://localhost:{port}"), "1.1.1.1", hi).0, 403);
        let (code, body) = post("/live/prompt", &ours, "1.1.1.1", hi);
        assert_eq!(code, 202, "{body}");
        assert!(body.contains(r#""ahead":0"#), "{body}");
        // One waiting prompt per visitor; a length cap; a queue cap.
        assert_eq!(post("/live/prompt", &ours, "1.1.1.1", hi).0, 429);
        assert_eq!(post("/live/prompt", &ours, "2.2.2.2", r#"{"text":"far too long for the cap"}"#).0, 413);
        let (code, body) = post("/live/prompt", &ours, "2.2.2.2", hi);
        assert_eq!(code, 202);
        assert!(body.contains(r#""ahead":1"#), "{body}");
        assert_eq!(post("/live/prompt", &ours, "3.3.3.3", hi).0, 503);
        // Prompts queue rather than replace each other, and a started one
        // frees its visitor's place.
        let first = prompts.recv().unwrap();
        let second = prompts.recv().unwrap();
        assert!(shared.pace.is_current(first.epoch) && shared.pace.is_current(second.epoch));
        shared.public.as_ref().unwrap().started(first.id, &shared.hub);
        assert_eq!(post("/live/prompt", &ours, "1.1.1.1", hi).0, 202);
        // Each viewer paces its own view.
        assert_eq!(post("/live/pace", &ours, "1.1.1.1", r#"{"paused":true}"#).0, 403);
    }

    #[test]
    fn a_slow_viewer_misses_only_bins_frames() {
        let hub = Hub::default();
        let (sub, _) = hub.subscribe();
        for i in 0..CLIENT_QUEUE + 5 {
            hub.publish("frame", &serde_json::json!({ "i": i }));
        }
        hub.publish("token", &serde_json::json!({"pos": 1}));
        hub.publish("prompt", &serde_json::json!({"tokens": []}));
        let mut got = Vec::new();
        while let Ok(Some(ev)) = sub.next(Duration::from_millis(20)) {
            got.push(String::from_utf8(ev.to_vec()).unwrap());
        }
        let frames = got.iter().filter(|e| e.starts_with("event: frame")).count();
        assert_eq!(frames, CLIENT_QUEUE);
        assert!(got[CLIENT_QUEUE].starts_with("event: token"), "{got:?}");
        assert!(
            got[CLIENT_QUEUE + 1].starts_with("event: prompt"),
            "{got:?}"
        );
        // Caught up: frames flow again.
        hub.publish("frame", &serde_json::json!({"i": -1}));
        assert!(sub.next(Duration::from_millis(20)).unwrap().is_some());
    }

    fn set(pace: &Pace, rate: Option<f64>, paused: Option<bool>, step: bool) {
        pace.apply(&PaceBody { rate, paused, step });
    }

    #[test]
    fn pace_limits_the_rate_steps_while_paused_and_ends_replaced_prompts() {
        let pace = Arc::new(Pace::default());
        let epoch = pace.new_prompt();
        let mut last = None;
        assert!(pace.wait(epoch, &mut last));
        set(&pace, Some(20.0), None, false);
        let t = Instant::now();
        assert!(pace.wait(epoch, &mut last));
        assert!(
            t.elapsed() >= Duration::from_millis(40),
            "{:?}",
            t.elapsed()
        );

        set(&pace, None, Some(true), false);
        set(&pace, None, None, true);
        set(&pace, None, Some(true), false); // re-pausing drops pending steps
        let (tx, rx) = mpsc::channel();
        let p = pace.clone();
        let waiter = std::thread::spawn(move || {
            let mut last = None;
            tx.send(p.wait(epoch, &mut last)).unwrap();
            p.wait(epoch, &mut last)
        });
        assert!(rx.recv_timeout(Duration::from_millis(100)).is_err());
        set(&pace, None, None, true);
        assert!(rx.recv_timeout(Duration::from_secs(5)).unwrap());
        let next = pace.new_prompt();
        assert!(!waiter.join().unwrap());
        assert!(!pace.is_current(epoch) && pace.is_current(next));
    }

    #[test]
    fn a_public_server_gzips_the_stream_event_by_event() {
        let root = tempfile::tempdir().unwrap();
        let (port, shared, _prompts) = start_with(root.path(), Some(Public::new(100, 4)));
        shared.hub.publish("status", &serde_json::json!({"state": "ready"}));
        let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
        s.write_all(b"GET /live/stream HTTP/1.1\r\nHost: x.hf.space\r\nAccept-Encoding: gzip, br\r\n\r\n")
            .unwrap();
        let mut r = io::BufReader::new(s);
        let mut head = String::new();
        loop {
            let mut line = String::new();
            r.read_line(&mut line).unwrap();
            head.push_str(&line);
            if line == "\r\n" {
                break;
            }
        }
        assert!(head.contains("Content-Encoding: gzip"), "{head}");
        // Each event arrives decodable on its own, before the stream ends.
        let mut z = io::BufReader::new(flate2::read::GzDecoder::new(r));
        let mut line = String::new();
        z.read_line(&mut line).unwrap();
        assert_eq!(line, "event: status\n");
        line.clear();
        z.read_line(&mut line).unwrap();
        assert_eq!(line, "data: {\"state\":\"ready\"}\n");
    }

    #[test]
    fn stream_replays_last_status_then_relays_events() {
        let root = tempfile::tempdir().unwrap();
        let (port, shared, _prompts) = start(root.path());
        shared
            .hub
            .publish("status", &serde_json::json!({"state": "loading"}));
        shared
            .hub
            .publish("pace", &serde_json::json!({"paused": true}));
        let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
        s.write_all(b"GET /live/stream HTTP/1.1\r\n\r\n").unwrap();
        let mut r = io::BufReader::new(s);
        let mut seen = String::new();
        let mut published = false;
        for _ in 0..20 {
            let mut line = String::new();
            r.read_line(&mut line).unwrap();
            seen.push_str(&line);
            if !published && seen.contains("data: {\"state\":\"loading\"}") {
                shared.hub.publish("frame", &serde_json::json!({"step": 0}));
                published = true;
            }
            if seen.contains("data: {\"step\":0}") {
                break;
            }
        }
        assert!(seen.contains("text/event-stream"), "{seen}");
        assert!(
            seen.contains("event: status\ndata: {\"state\":\"loading\"}"),
            "{seen}"
        );
        assert!(seen.contains("event: frame\ndata: {\"step\":0}"), "{seen}");
        assert!(
            seen.contains("event: pace\ndata: {\"paused\":true}"),
            "{seen}"
        );
    }
}
