//! Zero-dependency HTTP/1.1 parser and JSON / SSE response writer over [`std::net::TcpStream`].

use crate::{Error, Result};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::time::Duration;

const MAX_HEADER_LINE: usize = 16 * 1024;
const MAX_HEADERS: usize = 128;
const MAX_BODY_BYTES: usize = 32 * 1024 * 1024;
const HEADER_READ_TIMEOUT: Duration = Duration::from_secs(30);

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

fn read_crlf_line(reader: &mut BufReader<&TcpStream>, max_len: usize) -> Result<Option<String>> {
    let mut buf = Vec::new();
    loop {
        let available = reader.fill_buf().map_err(|e| Error::Io(format!("http read: {e}")))?;
        if available.is_empty() {
            if buf.is_empty() {
                return Ok(None);
            }
            break;
        }
        if let Some(pos) = available.iter().position(|&b| b == b'\n') {
            let take = pos + 1;
            if buf.len() + take > max_len {
                return Err(Error::Format("http header line exceeds 16 KiB limit".into()));
            }
            buf.extend_from_slice(&available[..take]);
            reader.consume(take);
            break;
        }
        let len = available.len();
        if buf.len() + len > max_len {
            return Err(Error::Format("http header line exceeds 16 KiB limit".into()));
        }
        buf.extend_from_slice(available);
        reader.consume(len);
    }
    while matches!(buf.last(), Some(b'\r' | b'\n')) {
        buf.pop();
    }
    String::from_utf8(buf).map(Some).map_err(|_| Error::Format("http header is not valid UTF-8".into()))
}

fn read_chunked_body(reader: &mut BufReader<&TcpStream>) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let Some(size_line) = read_crlf_line(reader, MAX_HEADER_LINE)? else {
            return Err(Error::Format("unexpected EOF in chunked request body".into()));
        };
        let hex_part = size_line.split(';').next().unwrap_or("").trim();
        let chunk_len = usize::from_str_radix(hex_part, 16)
            .map_err(|_| Error::Format(format!("invalid chunk size {hex_part:?}")))?;
        if chunk_len == 0 {
            let mut trailer_count = 0usize;
            loop {
                let Some(trailer) = read_crlf_line(reader, MAX_HEADER_LINE)? else {
                    return Err(Error::Format("unexpected EOF in chunked trailers".into()));
                };
                if trailer.is_empty() {
                    break;
                }
                trailer_count += 1;
                if trailer_count > MAX_HEADERS {
                    return Err(Error::Format("chunked trailers exceed 128-header limit".into()));
                }
            }
            break;
        }
        if out.len().saturating_add(chunk_len) > MAX_BODY_BYTES {
            return Err(Error::InvalidArgument("request body exceeds 32 MiB limit".into()));
        }
        let start = out.len();
        out.resize(start + chunk_len, 0);
        reader.read_exact(&mut out[start..]).map_err(|e| Error::Io(format!("chunked body read: {e}")))?;
        match read_crlf_line(reader, MAX_HEADER_LINE)? {
            Some(s) if s.is_empty() => {}
            _ => return Err(Error::Format("missing CRLF delimiter after chunk payload".into())),
        }
    }
    Ok(out)
}

/// Read one HTTP/1.1 request from `stream`. Returns `Ok(None)` on clean EOF before a request line.
pub fn read_request(stream: &TcpStream) -> Result<Option<HttpRequest>> {
    let _ = stream.set_read_timeout(Some(HEADER_READ_TIMEOUT));
    let mut reader = BufReader::new(stream);
    let Some(req_line) = read_crlf_line(&mut reader, MAX_HEADER_LINE)? else {
        return Ok(None);
    };
    if req_line.is_empty() {
        return Ok(None);
    }
    let mut parts = req_line.split_whitespace();
    let method = parts.next().ok_or_else(|| Error::Format("missing HTTP method".into()))?.to_ascii_uppercase();
    let raw_target = parts.next().ok_or_else(|| Error::Format("missing HTTP target".into()))?;
    let _version = parts.next().ok_or_else(|| Error::Format("missing HTTP version".into()))?;
    if parts.next().is_some() {
        return Err(Error::Format("malformed HTTP request line".into()));
    }
    let (path, query) = match raw_target.split_once('?') {
        Some((p, q)) => (p.to_string(), q.to_string()),
        None => (raw_target.to_string(), String::new()),
    };

    let mut headers = HashMap::new();
    let mut saw_blank_terminator = false;
    for _ in 0..=MAX_HEADERS {
        let Some(line) = read_crlf_line(&mut reader, MAX_HEADER_LINE)? else {
            return Err(Error::Format("unexpected EOF in HTTP headers".into()));
        };
        if line.is_empty() {
            saw_blank_terminator = true;
            break;
        }
        if headers.len() >= MAX_HEADERS {
            return Err(Error::Format("HTTP request exceeds 128-header limit".into()));
        }
        let Some((name, val)) = line.split_once(':') else {
            return Err(Error::Format(format!("malformed HTTP header {line:?}")));
        };
        let key = name.trim().to_ascii_lowercase();
        let val = val.trim().to_string();
        if (key == "content-length" || key == "transfer-encoding") && headers.contains_key(&key) {
            return Err(Error::Format(format!("duplicate HTTP {key} header")));
        }
        headers.insert(key, val);
    }
    if !saw_blank_terminator {
        return Err(Error::Format("HTTP request exceeds 128-header limit".into()));
    }
    if headers.contains_key("transfer-encoding") && headers.contains_key("content-length") {
        return Err(Error::Format("conflicting Transfer-Encoding and Content-Length headers".into()));
    }

    let is_chunked = headers
        .get("transfer-encoding")
        .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"));
    let body = if is_chunked {
        read_chunked_body(&mut reader)?
    } else if let Some(cl) = headers.get("content-length") {
        let len: usize = cl.parse().map_err(|_| Error::Format(format!("invalid Content-Length {cl:?}")))?;
        if len > MAX_BODY_BYTES {
            return Err(Error::InvalidArgument("request body exceeds 32 MiB limit".into()));
        }
        let mut buf = vec![0u8; len];
        if len > 0 {
            reader.read_exact(&mut buf).map_err(|e| Error::Io(format!("http body read: {e}")))?;
        }
        buf
    } else {
        Vec::new()
    };
    let _ = stream.set_read_timeout(None);
    Ok(Some(HttpRequest { method, path, query, headers, body }))
}

fn status_reason(code: u16) -> &'static str {
    match code {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        405 => "Method Not Allowed",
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
