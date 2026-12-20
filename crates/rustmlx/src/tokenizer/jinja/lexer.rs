//! Jinja2 template and expression lexer with Hugging Face / GGUF reference whitespace rules
//! (`keep_trailing_newline = false`, `lstrip_blocks = true`, `trim_blocks = true`).

use crate::{Error, Result};

/// Token inside `{{ ... }}` or `{% ... %}`.
#[derive(Clone, Debug, PartialEq)]
pub enum Tok {
    Ident(String),
    Int(i64),
    Float(f64),
    Str(String),
    Plus,
    Minus,
    Star,
    StarStar,
    Slash,
    SlashSlash,
    Percent,
    Tilde,
    EqEq,
    BangEq,
    Lt,
    Le,
    Gt,
    Ge,
    Assign,
    Pipe,
    Dot,
    Comma,
    Colon,
    LParen,
    RParen,
    LBracket,
    RBracket,
    LBrace,
    RBrace,
}

/// Top-level template chunk produced by the outer lexer.
#[derive(Clone, Debug)]
pub enum Piece {
    Raw(String),
    Expr(Vec<Tok>),
    Stmt(Vec<Tok>),
}

fn syn_err(msg: impl Into<String>) -> Error {
    Error::Format(format!("chat_template syntax error: {}", msg.into()))
}

/// Tokenize a Jinja2 template string into top-level `Raw`, `Expr` (`{{ ... }}`), and `Stmt`
/// (`{% ... %}`) pieces while applying `keep_trailing_newline = false`, `lstrip_blocks = true`,
/// `trim_blocks = true`, and explicit `-` / `+` whitespace markers.
pub fn lex_template(raw_source: &str) -> Result<Vec<Piece>> {
    // `keep_trailing_newline = false`: drop at most one final newline at EOF.
    let source = raw_source
        .strip_suffix("\r\n")
        .or_else(|| raw_source.strip_suffix('\n'))
        .unwrap_or(raw_source);
    let bytes = source.as_bytes();
    let n = bytes.len();
    let mut pieces: Vec<Piece> = Vec::new();
    let mut raw_buf = String::new();
    let mut pos = 0usize;

    while pos < n {
        if bytes[pos] == b'{' && pos + 1 < n && matches!(bytes[pos + 1], b'{' | b'%' | b'#') {
            let tag_start = pos;
            let kind = bytes[pos + 1];
            pos += 2;

            // Opening whitespace marker (`-` or `+`)
            let strip_left = if pos < n && bytes[pos] == b'-' {
                pos += 1;
                StripLeft::All
            } else if pos < n && bytes[pos] == b'+' && kind != b'{' {
                pos += 1;
                StripLeft::Keep
            } else if kind == b'%' || kind == b'#' {
                StripLeft::LstripBlock
            } else {
                StripLeft::Keep
            };

            apply_strip_left(&mut raw_buf, source, tag_start, strip_left);
            if !raw_buf.is_empty() {
                pieces.push(Piece::Raw(std::mem::take(&mut raw_buf)));
            }

            if kind == b'#' {
                // Comment `{# ... #}`
                let Some(rel_end) = source[pos..].find("#}") else {
                    return Err(syn_err("unclosed comment '{#'"));
                };
                let close_at = pos + rel_end;
                let strip_right = close_at > pos && bytes[close_at - 1] == b'-';
                pos = close_at + 2;
                pos = advance_after_close(bytes, pos, strip_right, true);
                continue;
            }

            let close_char = if kind == b'{' { b'}' } else { b'%' };
            let (toks, after_close, strip_right) = lex_tag_tokens(source, pos, close_char)?;
            pos = advance_after_close(bytes, after_close, strip_right, kind == b'%');

            if kind == b'{' {
                if toks.is_empty() {
                    return Err(syn_err("empty '{{ }}' expression"));
                }
                pieces.push(Piece::Expr(toks));
            } else if toks.len() == 1 && matches!(&toks[0], Tok::Ident(s) if s == "raw") {
                // `{% raw %} ... {% endraw %}` literal block
                let (lit, next_pos) = scan_raw_block(source, pos)?;
                raw_buf.push_str(&lit);
                pos = next_pos;
            } else {
                if toks.is_empty() {
                    return Err(syn_err("empty '{% %}' statement"));
                }
                pieces.push(Piece::Stmt(toks));
            }
        } else {
            // Copy UTF-8 up to the next `{` (or EOF).
            let next_brace = source[pos..]
                .find('{')
                .map_or(n, |off| pos + off);
            if next_brace > pos {
                raw_buf.push_str(&source[pos..next_brace]);
                pos = next_brace;
            } else {
                raw_buf.push('{');
                pos += 1;
            }
        }
    }

    if !raw_buf.is_empty() {
        pieces.push(Piece::Raw(raw_buf));
    }
    Ok(pieces)
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum StripLeft {
    All,
    LstripBlock,
    Keep,
}

fn apply_strip_left(raw_buf: &mut String, source: &str, tag_start: usize, mode: StripLeft) {
    match mode {
        StripLeft::Keep => {}
        StripLeft::All => {
            let trimmed_len = raw_buf.trim_end_matches(|c: char| c.is_ascii_whitespace()).len();
            raw_buf.truncate(trimmed_len);
        }
        StripLeft::LstripBlock => {
            let prefix = &source.as_bytes()[..tag_start];
            let line_start = prefix
                .iter()
                .rposition(|&b| b == b'\n')
                .map_or(0, |idx| idx + 1);
            let indent = &prefix[line_start..tag_start];
            if !indent.is_empty() && indent.iter().all(|&b| b == b' ' || b == b'\t') {
                let drop_n = indent.len().min(raw_buf.len());
                let tail = &raw_buf.as_bytes()[raw_buf.len() - drop_n..];
                if tail == indent {
                    raw_buf.truncate(raw_buf.len() - drop_n);
                }
            }
        }
    }
}

fn advance_after_close(bytes: &[u8], mut pos: usize, strip_all: bool, trim_block: bool) -> usize {
    let n = bytes.len();
    if strip_all {
        while pos < n && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
    } else if trim_block {
        if pos + 1 < n && bytes[pos] == b'\r' && bytes[pos + 1] == b'\n' {
            pos += 2;
        } else if pos < n && bytes[pos] == b'\n' {
            pos += 1;
        }
    }
    pos
}

fn scan_raw_block(source: &str, start: usize) -> Result<(String, usize)> {
    let bytes = source.as_bytes();
    let n = bytes.len();
    let mut i = start;
    let mut out = String::new();
    while i < n {
        if bytes[i] == b'{' && i + 1 < n && bytes[i + 1] == b'%' {
            let tag_open = i;
            let mut j = i + 2;
            let mut strip_l = StripLeft::LstripBlock;
            if j < n && bytes[j] == b'-' {
                strip_l = StripLeft::All;
                j += 1;
            } else if j < n && bytes[j] == b'+' {
                strip_l = StripLeft::Keep;
                j += 1;
            }
            while j < n && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if source[j..].starts_with("endraw") {
                j += 6;
                while j < n && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                let strip_r = if j < n && bytes[j] == b'-' {
                    j += 1;
                    true
                } else {
                    false
                };
                if j + 1 < n && bytes[j] == b'%' && bytes[j + 1] == b'}' {
                    apply_strip_left(&mut out, source, tag_open, strip_l);
                    let after = advance_after_close(bytes, j + 2, strip_r, true);
                    return Ok((out, after));
                }
            }
        }
        let Some(ch) = source[i..].chars().next() else {
            break;
        };
        out.push(ch);
        i += ch.len_utf8();
    }
    Err(syn_err("unclosed '{% raw %}' block"))
}

fn lex_tag_tokens(source: &str, start: usize, close_char: u8) -> Result<(Vec<Tok>, usize, bool)> {
    let bytes = source.as_bytes();
    let n = bytes.len();
    let mut i = start;
    let mut toks: Vec<Tok> = Vec::new();
    let mut brace_depth = 0usize;

    while i < n {
        // Skip whitespace inside tag
        while i < n && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= n {
            break;
        }

        // Check `-}}` / `-%}`
        if bytes[i] == b'-'
            && i + 2 < n
            && bytes[i + 1] == close_char
            && bytes[i + 2] == b'}'
            && (close_char != b'}' || brace_depth == 0)
        {
            return Ok((toks, i + 3, true));
        }
        // Check `+}}` / `+%}`
        if bytes[i] == b'+'
            && i + 2 < n
            && bytes[i + 1] == close_char
            && bytes[i + 2] == b'}'
            && (close_char != b'}' || brace_depth == 0)
        {
            return Ok((toks, i + 3, false));
        }
        // Check `}}` / `%}`
        if bytes[i] == close_char
            && i + 1 < n
            && bytes[i + 1] == b'}'
            && (close_char != b'}' || brace_depth == 0)
        {
            return Ok((toks, i + 2, false));
        }

        let b = bytes[i];
        match b {
            b'\'' | b'"' => {
                let (s, next_i) = lex_string(source, i, b)?;
                i = next_i;
                // Implicit adjacent string literal concatenation (`"a " "b "`)
                if let Some(Tok::Str(prev)) = toks.last_mut() {
                    prev.push_str(&s);
                } else {
                    toks.push(Tok::Str(s));
                }
            }
            b'0'..=b'9' => {
                let (num_tok, next_i) = lex_number(source, i)?;
                toks.push(num_tok);
                i = next_i;
            }
            b'a'..=b'z' | b'A'..=b'Z' | b'_' => {
                let s0 = i;
                i += 1;
                while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                toks.push(Tok::Ident(source[s0..i].to_string()));
            }
            b'+' => {
                toks.push(Tok::Plus);
                i += 1;
            }
            b'-' => {
                toks.push(Tok::Minus);
                i += 1;
            }
            b'*' => {
                if i + 1 < n && bytes[i + 1] == b'*' {
                    toks.push(Tok::StarStar);
                    i += 2;
                } else {
                    toks.push(Tok::Star);
                    i += 1;
                }
            }
            b'/' => {
                if i + 1 < n && bytes[i + 1] == b'/' {
                    toks.push(Tok::SlashSlash);
                    i += 2;
                } else {
                    toks.push(Tok::Slash);
                    i += 1;
                }
            }
            b'%' => {
                toks.push(Tok::Percent);
                i += 1;
            }
            b'~' => {
                toks.push(Tok::Tilde);
                i += 1;
            }
            b'=' => {
                if i + 1 < n && bytes[i + 1] == b'=' {
                    toks.push(Tok::EqEq);
                    i += 2;
                } else {
                    toks.push(Tok::Assign);
                    i += 1;
                }
            }
            b'!' => {
                if i + 1 < n && bytes[i + 1] == b'=' {
                    toks.push(Tok::BangEq);
                    i += 2;
                } else {
                    return Err(syn_err("unexpected '!' (use 'not' or '!=')"));
                }
            }
            b'<' => {
                if i + 1 < n && bytes[i + 1] == b'=' {
                    toks.push(Tok::Le);
                    i += 2;
                } else {
                    toks.push(Tok::Lt);
                    i += 1;
                }
            }
            b'>' => {
                if i + 1 < n && bytes[i + 1] == b'=' {
                    toks.push(Tok::Ge);
                    i += 2;
                } else {
                    toks.push(Tok::Gt);
                    i += 1;
                }
            }
            b'|' => {
                toks.push(Tok::Pipe);
                i += 1;
            }
            b'.' => {
                toks.push(Tok::Dot);
                i += 1;
            }
            b',' => {
                toks.push(Tok::Comma);
                i += 1;
            }
            b':' => {
                toks.push(Tok::Colon);
                i += 1;
            }
            b'(' => {
                toks.push(Tok::LParen);
                i += 1;
            }
            b')' => {
                toks.push(Tok::RParen);
                i += 1;
            }
            b'[' => {
                toks.push(Tok::LBracket);
                i += 1;
            }
            b']' => {
                toks.push(Tok::RBracket);
                i += 1;
            }
            b'{' => {
                brace_depth += 1;
                toks.push(Tok::LBrace);
                i += 1;
            }
            b'}' => {
                if brace_depth == 0 {
                    return Err(syn_err("unmatched '}' inside template tag"));
                }
                brace_depth -= 1;
                toks.push(Tok::RBrace);
                i += 1;
            }
            _ => {
                let ch = source[i..].chars().next().unwrap_or('?');
                return Err(syn_err(format!("unexpected character {ch:?} in tag")));
            }
        }
    }

    Err(syn_err(format!(
        "unclosed template tag (expected '{}')",
        if close_char == b'}' { "}}" } else { "%}" }
    )))
}

fn lex_string(source: &str, start: usize, quote: u8) -> Result<(String, usize)> {
    let bytes = source.as_bytes();
    let n = bytes.len();
    let mut i = start + 1;
    let mut out = String::new();
    while i < n {
        let b = bytes[i];
        if b == quote {
            return Ok((out, i + 1));
        }
        if b == b'\\' {
            i += 1;
            if i >= n {
                return Err(syn_err("unterminated escape sequence in string literal"));
            }
            match bytes[i] {
                b'n' => {
                    out.push('\n');
                    i += 1;
                }
                b'r' => {
                    out.push('\r');
                    i += 1;
                }
                b't' => {
                    out.push('\t');
                    i += 1;
                }
                b'\\' => {
                    out.push('\\');
                    i += 1;
                }
                b'\'' => {
                    out.push('\'');
                    i += 1;
                }
                b'"' => {
                    out.push('"');
                    i += 1;
                }
                b'0' => {
                    out.push('\0');
                    i += 1;
                }
                b'b' => {
                    out.push('\u{08}');
                    i += 1;
                }
                b'f' => {
                    out.push('\u{0c}');
                    i += 1;
                }
                b'x' => {
                    if i + 3 > n {
                        return Err(syn_err("truncated \\xHH escape"));
                    }
                    let hex = &source[i + 1..i + 3];
                    let code = u8::from_str_radix(hex, 16)
                        .map_err(|_| syn_err(format!("invalid \\x{hex} escape")))?;
                    out.push(code as char);
                    i += 3;
                }
                b'u' => {
                    if i + 5 > n {
                        return Err(syn_err("truncated \\uHHHH escape"));
                    }
                    let hex = &source[i + 1..i + 5];
                    let code = u32::from_str_radix(hex, 16)
                        .ok()
                        .and_then(char::from_u32)
                        .ok_or_else(|| syn_err(format!("invalid \\u{hex} escape")))?;
                    out.push(code);
                    i += 5;
                }
                b'\n' => {
                    i += 1;
                }
                _ => {
                    let ch = source[i..].chars().next().unwrap_or('\\');
                    out.push('\\');
                    out.push(ch);
                    i += ch.len_utf8();
                }
            }
        } else {
            let ch = source[i..].chars().next().unwrap_or('\0');
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    Err(syn_err("unterminated string literal"))
}

fn lex_number(source: &str, start: usize) -> Result<(Tok, usize)> {
    let bytes = source.as_bytes();
    let n = bytes.len();
    let mut i = start;
    let mut is_float = false;

    while i < n && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
        i += 1;
    }
    if i + 1 < n && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit() {
        is_float = true;
        i += 1;
        while i < n && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
            i += 1;
        }
    }
    if i < n && matches!(bytes[i], b'e' | b'E') {
        is_float = true;
        i += 1;
        if i < n && matches!(bytes[i], b'+' | b'-') {
            i += 1;
        }
        let exp_start = i;
        while i < n && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == exp_start {
            return Err(syn_err("invalid float exponent"));
        }
    }

    let clean: String = source[start..i].chars().filter(|&c| c != '_').collect();
    if is_float {
        let f: f64 = clean
            .parse()
            .map_err(|_| syn_err(format!("invalid float literal {clean:?}")))?;
        Ok((Tok::Float(f), i))
    } else {
        let v: i64 = clean
            .parse()
            .map_err(|_| syn_err(format!("invalid integer literal {clean:?}")))?;
        Ok((Tok::Int(v), i))
    }
}
