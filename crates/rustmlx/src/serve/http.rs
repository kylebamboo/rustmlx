//! Zero-dependency HTTP/1.1 parser and JSON / SSE response writer over [`std::net::TcpStream`].

use crate::{Error, Result};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

const MAX_HEADER_LINE: usize = 16 * 1024;
const MAX_HEADERS: usize = 128;
const MAX_BODY_BYTES: usize = 32 * 1024 * 1024;
/// Default total deadline covering both HTTP headers and request body.
pub const DEFAULT_REQUEST_READ_TIMEOUT: Duration = Duration::from_secs(30);
/// Upper bound on each individual socket read timeout so shutdown checks stay responsive.
const SHUTDOWN_CHECK_SLICE: Duration = Duration::from_millis(100);

/// Classified error from reading an HTTP/1.1 request with a whole-request deadline.
#[derive(Debug)]
pub enum ReadRequestError {
    /// Whole-request read deadline expired before headers + body completed (`408`).
    Timeout,
    /// Request body exceeded `MAX_BODY_BYTES` (`413`).
    PayloadTooLarge(String),
    /// Malformed HTTP syntax or unexpected peer I/O failure (`400`).
    BadRequest(String),
    /// Server shutdown interrupted an idle/partial read; drop the connection silently.
    Aborted,
}

impl ReadRequestError {
    fn into_crate_error(self) -> Error {
        match self {
            ReadRequestError::Timeout => Error::Io("HTTP request read timed out".into()),
            ReadRequestError::PayloadTooLarge(msg) => Error::InvalidArgument(msg),
            ReadRequestError::BadRequest(msg) => Error::Format(msg),
            ReadRequestError::Aborted => Error::Io("server is shutting down".into()),
        }
    }
}

/// [`Read`] adapter that enforces a single wall-clock `deadline` across every underlying
/// `TcpStream::read` call (headers + body) while periodically checking `is_shutdown`.
struct DeadlineReader<'a, F> {
    stream: &'a TcpStream,
    deadline: Instant,
    is_shutdown: F,
    timed_out: bool,
    aborted: bool,
}

impl<F: Fn() -> bool> Read for DeadlineReader<'_, F> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        loop {
            if (self.is_shutdown)() {
                self.aborted = true;
                return Err(std::io::Error::new(ErrorKind::Interrupted, "server shutting down"));
            }
            let Some(rem) = self.deadline.checked_duration_since(Instant::now()).filter(|d| !d.is_zero()) else {
                self.timed_out = true;
                return Err(std::io::Error::new(ErrorKind::TimedOut, "request read deadline exceeded"));
            };
            let slice = rem.min(SHUTDOWN_CHECK_SLICE).max(Duration::from_millis(1));
            let _ = self.stream.set_read_timeout(Some(slice));
            match (&*self.stream).read(buf) {
                Ok(n) => return Ok(n),
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) if matches!(e.kind(), ErrorKind::TimedOut | ErrorKind::WouldBlock) => {
                    if (self.is_shutdown)() {
                        self.aborted = true;
                        return Err(std::io::Error::new(ErrorKind::Interrupted, "server shutting down"));
                    }
                    if Instant::now() >= self.deadline {
                        self.timed_out = true;
                        return Err(std::io::Error::new(ErrorKind::TimedOut, "request read deadline exceeded"));
                    }
                }
                Err(e) => return Err(e),
            }
        }
    }
}

fn classify_io_err<F>(reader: &BufReader<DeadlineReader<'_, F>>, ctx: &str, e: &std::io::Error) -> ReadRequestError {
    if reader.get_ref().aborted {
        ReadRequestError::Aborted
    } else if reader.get_ref().timed_out || matches!(e.kind(), ErrorKind::TimedOut | ErrorKind::WouldBlock) {
        ReadRequestError::Timeout
    } else {
        ReadRequestError::BadRequest(format!("{ctx}: {e}"))
    }
}

/// Parsed HTTP/1.1 request.
#[derive(Debug)]
pub struct HttpRequest {
    pub method: String,
    pub path: String,
    /// Raw query string after `?` (empty when absent), e.g. `action=save` on `/slots/0?action=save`.
    pub query: String,
    pub headers: HashMap<String, String>,
    pub body: Vec<u8>,
}

fn read_crlf_line<F: Fn() -> bool>(
    reader: &mut BufReader<DeadlineReader<'_, F>>,
    max_len: usize,
) -> std::result::Result<Option<String>, ReadRequestError> {
    let mut buf = Vec::new();
    loop {
        let available = match reader.fill_buf() {
            Ok(b) => b,
            Err(e) => return Err(classify_io_err(reader, "http read", &e)),
        };
        if available.is_empty() {
            if buf.is_empty() {
                return Ok(None);
            }
            break;
        }
        if let Some(pos) = available.iter().position(|&b| b == b'\n') {
            let take = pos + 1;
            if buf.len() + take > max_len {
                return Err(ReadRequestError::BadRequest("http header line exceeds 16 KiB limit".into()));
            }
            buf.extend_from_slice(&available[..take]);
            reader.consume(take);
            break;
        }
        let len = available.len();
        if buf.len() + len > max_len {
            return Err(ReadRequestError::BadRequest("http header line exceeds 16 KiB limit".into()));
        }
        buf.extend_from_slice(available);
        reader.consume(len);
    }
    while matches!(buf.last(), Some(b'\r' | b'\n')) {
        buf.pop();
    }
    String::from_utf8(buf)
        .map(Some)
        .map_err(|_| ReadRequestError::BadRequest("http header is not valid UTF-8".into()))
}

fn read_chunked_body<F: Fn() -> bool>(
    reader: &mut BufReader<DeadlineReader<'_, F>>,
) -> std::result::Result<Vec<u8>, ReadRequestError> {
    let mut out = Vec::new();
    loop {
        let Some(size_line) = read_crlf_line(reader, MAX_HEADER_LINE)? else {
            return Err(ReadRequestError::BadRequest("unexpected EOF in chunked request body".into()));
        };
        let hex_part = size_line.split(';').next().unwrap_or("").trim();
        let chunk_len = usize::from_str_radix(hex_part, 16)
            .map_err(|_| ReadRequestError::BadRequest(format!("invalid chunk size {hex_part:?}")))?;
        if chunk_len == 0 {
            let mut trailer_count = 0usize;
            loop {
                let Some(trailer) = read_crlf_line(reader, MAX_HEADER_LINE)? else {
                    return Err(ReadRequestError::BadRequest("unexpected EOF in chunked trailers".into()));
                };
                if trailer.is_empty() {
                    break;
                }
                trailer_count += 1;
                if trailer_count > MAX_HEADERS {
                    return Err(ReadRequestError::BadRequest("chunked trailers exceed 128-header limit".into()));
                }
            }
            break;
        }
        if out.len().saturating_add(chunk_len) > MAX_BODY_BYTES {
            return Err(ReadRequestError::PayloadTooLarge("request body exceeds 32 MiB limit".into()));
        }
        let start = out.len();
        out.resize(start + chunk_len, 0);
        if let Err(e) = reader.read_exact(&mut out[start..]) {
            return Err(classify_io_err(reader, "chunked body read", &e));
        }
        match read_crlf_line(reader, MAX_HEADER_LINE)? {
            Some(s) if s.is_empty() => {}
            _ => return Err(ReadRequestError::BadRequest("missing CRLF delimiter after chunk payload".into())),
        }
    }
    Ok(out)
}

/// Read one HTTP/1.1 request from `stream` with a total `timeout` spanning headers + body.
/// Returns `Ok(None)` on clean EOF before a request line.
pub fn read_request_classified(
    stream: &TcpStream,
    timeout: Duration,
    is_shutdown: impl Fn() -> bool,
) -> std::result::Result<Option<HttpRequest>, ReadRequestError> {
    let dr = DeadlineReader {
        stream,
        deadline: Instant::now() + timeout,
        is_shutdown,
        timed_out: false,
        aborted: false,
    };
    let mut reader = BufReader::new(dr);
    let res = read_request_inner(&mut reader);
    let _ = stream.set_read_timeout(None);
    res
}

fn read_request_inner<F: Fn() -> bool>(
    reader: &mut BufReader<DeadlineReader<'_, F>>,
) -> std::result::Result<Option<HttpRequest>, ReadRequestError> {
    let Some(req_line) = read_crlf_line(reader, MAX_HEADER_LINE)? else {
        return Ok(None);
    };
    if req_line.is_empty() {
        return Ok(None);
    }
    let mut parts = req_line.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| ReadRequestError::BadRequest("missing HTTP method".into()))?
        .to_ascii_uppercase();
    let raw_target = parts
        .next()
        .ok_or_else(|| ReadRequestError::BadRequest("missing HTTP target".into()))?;
    let _version = parts
        .next()
        .ok_or_else(|| ReadRequestError::BadRequest("missing HTTP version".into()))?;
    if parts.next().is_some() {
        return Err(ReadRequestError::BadRequest("malformed HTTP request line".into()));
    }
    let (path, query) = match raw_target.split_once('?') {
        Some((p, q)) => (p.to_string(), q.to_string()),
        None => (raw_target.to_string(), String::new()),
    };

    let mut headers = HashMap::new();
    let mut saw_blank_terminator = false;
    for _ in 0..=MAX_HEADERS {
        let Some(line) = read_crlf_line(reader, MAX_HEADER_LINE)? else {
            return Err(ReadRequestError::BadRequest("unexpected EOF in HTTP headers".into()));
        };
        if line.is_empty() {
            saw_blank_terminator = true;
            break;
        }
        if headers.len() >= MAX_HEADERS {
            return Err(ReadRequestError::BadRequest("HTTP request exceeds 128-header limit".into()));
        }
        let Some((name, val)) = line.split_once(':') else {
            return Err(ReadRequestError::BadRequest(format!("malformed HTTP header {line:?}")));
        };
        let key = name.trim().to_ascii_lowercase();
        let val = val.trim().to_string();
        if (key == "content-length" || key == "transfer-encoding") && headers.contains_key(&key) {
            return Err(ReadRequestError::BadRequest(format!("duplicate HTTP {key} header")));
        }
        headers.insert(key, val);
    }
    if !saw_blank_terminator {
        return Err(ReadRequestError::BadRequest("HTTP request exceeds 128-header limit".into()));
    }
    if headers.contains_key("transfer-encoding") && headers.contains_key("content-length") {
        return Err(ReadRequestError::BadRequest("conflicting Transfer-Encoding and Content-Length headers".into()));
    }

    let is_chunked = headers
        .get("transfer-encoding")
        .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"));
    let body = if is_chunked {
        read_chunked_body(reader)?
    } else if let Some(cl) = headers.get("content-length") {
        let len: usize = cl
            .parse()
            .map_err(|_| ReadRequestError::BadRequest(format!("invalid Content-Length {cl:?}")))?;
        if len > MAX_BODY_BYTES {
            return Err(ReadRequestError::PayloadTooLarge("request body exceeds 32 MiB limit".into()));
        }
        let mut buf = vec![0u8; len];
        if len > 0 && let Err(e) = reader.read_exact(&mut buf) {
            return Err(classify_io_err(reader, "http body read", &e));
        }
        buf
    } else {
        Vec::new()
    };
    Ok(Some(HttpRequest { method, path, query, headers, body }))
}

/// Read one HTTP/1.1 request from `stream` with [`DEFAULT_REQUEST_READ_TIMEOUT`].
/// Returns `Ok(None)` on clean EOF before a request line.
pub fn read_request(stream: &TcpStream) -> Result<Option<HttpRequest>> {
    read_request_with_timeout(stream, DEFAULT_REQUEST_READ_TIMEOUT)
}

/// Read one HTTP/1.1 request from `stream` with an explicit whole-request `timeout`.
pub fn read_request_with_timeout(stream: &TcpStream, timeout: Duration) -> Result<Option<HttpRequest>> {
    read_request_classified(stream, timeout, || false).map_err(ReadRequestError::into_crate_error)
}

/// Write the appropriate HTTP error response (`408`, `413`, or `400`) for a [`ReadRequestError`].
pub fn write_read_error(stream: &mut TcpStream, err: &ReadRequestError) {
    match err {
        ReadRequestError::Aborted => {}
        ReadRequestError::Timeout => {
            let _ = stream.set_write_timeout(Some(Duration::from_millis(500)));
            let _ = write_error(stream, 408, "request_timeout", "HTTP request read timed out");
        }
        ReadRequestError::PayloadTooLarge(msg) => {
            let _ = write_error(stream, 413, "invalid_request_error", msg);
        }
        ReadRequestError::BadRequest(msg) => {
            let _ = write_error(stream, 400, "invalid_request_error", msg);
        }
    }
}

fn status_reason(code: u16) -> &'static str {
    match code {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        409 => "Conflict",
        413 => "Payload Too Large",
        429 => "Too Many Requests",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        503 => "Service Unavailable",
        507 => "Insufficient Storage",
        _ => "Response",
    }
}

/// Write a complete `application/json` HTTP/1.1 response with permissive local CORS headers.
/// Every `429` (OpenAI-, Anthropic- and Ollama-format bodies alike) carries `Retry-After: 1`.
pub fn write_json(stream: &mut TcpStream, code: u16, body: &str) -> std::io::Result<()> {
    let reason = status_reason(code);
    let bytes = body.as_bytes();
    let retry_after = if code == 429 { "Retry-After: 1\r\n" } else { "" };
    write!(
        stream,
        "HTTP/1.1 {code} {reason}\r\n\
         Content-Type: application/json; charset=utf-8\r\n\
         Content-Length: {}\r\n\
         {retry_after}\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Headers: *\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Connection: close\r\n\r\n",
        bytes.len()
    )?;
    stream.write_all(bytes)?;
    stream.flush()
}

/// Write a `204 No Content` CORS preflight response.
pub fn write_cors_preflight(stream: &mut TcpStream) -> std::io::Result<()> {
    write!(
        stream,
        "HTTP/1.1 204 No Content\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Headers: *\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Access-Control-Max-Age: 86400\r\n\
         Content-Length: 0\r\n\
         Connection: close\r\n\r\n"
    )?;
    stream.flush()
}

/// Write an OpenAI-compatible JSON error response (`{"error":{"message":...,"type":...}}`).
pub fn write_error(stream: &mut TcpStream, code: u16, err_type: &str, message: &str) -> std::io::Result<()> {
    let body = format!(
        "{{\"error\":{{\"message\":{},\"type\":{},\"code\":{code}}}}}",
        super::chat::json_quote(message),
        super::chat::json_quote(err_type)
    );
    write_json(stream, code, &body)
}

/// Begin an HTTP/1.1 Server-Sent Events (`text/event-stream`) stream.
pub fn begin_sse(stream: &mut TcpStream) -> std::io::Result<()> {
    write!(
        stream,
        "HTTP/1.1 200 OK\r\n\
         Content-Type: text/event-stream; charset=utf-8\r\n\
         Cache-Control: no-cache\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Headers: *\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         X-Accel-Buffering: no\r\n\
         Connection: close\r\n\r\n"
    )?;
    stream.flush()
}

/// Send one `data: <payload>\n\n` SSE frame and flush immediately.
pub fn write_sse_data(stream: &mut TcpStream, data: &str) -> std::io::Result<()> {
    stream.write_all(b"data: ")?;
    stream.write_all(data.as_bytes())?;
    stream.write_all(b"\n\n")?;
    stream.flush()
}

/// Begin an HTTP/1.1 newline-delimited JSON (`application/x-ndjson`) stream (Ollama `/api/*`).
pub fn begin_ndjson(stream: &mut TcpStream) -> std::io::Result<()> {
    write!(
        stream,
        "HTTP/1.1 200 OK\r\n\
         Content-Type: application/x-ndjson; charset=utf-8\r\n\
         Cache-Control: no-cache\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Headers: *\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         X-Accel-Buffering: no\r\n\
         Connection: close\r\n\r\n"
    )?;
    stream.flush()
}

/// Send one `<json>\n` NDJSON frame and flush immediately.
pub fn write_ndjson_line(stream: &mut TcpStream, line: &str) -> std::io::Result<()> {
    stream.write_all(line.as_bytes())?;
    stream.write_all(b"\n")?;
    stream.flush()
}
