//! Recursive-descent block & statement parser for Jinja2 chat templates.

use super::ast::{AssignTarget, CallArgs, MacroDef, MacroParam, Stmt};
use super::expr_parser::ExprParser;
use super::lexer::{Piece, Tok};
use crate::{Error, Result};

pub(super) fn perr(msg: impl Into<String>) -> Error {
    Error::Format(format!("chat_template parse error: {}", msg.into()))
}

/// Parse lexed [`Piece`]s into a top-level statement block.
pub fn parse_pieces(pieces: &[Piece]) -> Result<Vec<Stmt>> {
    let mut p = BlockParser { pieces, pos: 0 };
    let (stmts, stop) = p.parse_until(&[])?;
    if let Some(kw) = stop {
        return Err(perr(format!("unexpected '{{% {kw} %}}' at top level")));
    }
    Ok(stmts)
}

struct BlockParser<'a> {
    pieces: &'a [Piece],
    pos: usize,
}

impl<'a> BlockParser<'a> {
    fn parse_until(&mut self, end_keywords: &[&str]) -> Result<(Vec<Stmt>, Option<String>)> {
        let mut out = Vec::new();
        while self.pos < self.pieces.len() {
            match &self.pieces[self.pos] {
                Piece::Raw(s) => {
                    self.pos += 1;
                    if !s.is_empty() {
                        out.push(Stmt::Raw(s.clone()));
                    }
                }
                Piece::Expr(toks) => {
                    self.pos += 1;
                    let mut ep = ExprParser::new(toks);
                    let expr = ep.parse_tuple_or_expr(true)?;
                    ep.expect_end()?;
                    out.push(Stmt::Output(expr));
                }
                Piece::Stmt(toks) => {
                    let Some(Tok::Ident(kw)) = toks.first() else {
                        return Err(perr("statement tag must start with a keyword"));
                    };
                    if end_keywords.contains(&kw.as_str()) {
                        return Ok((out, Some(kw.clone())));
                    }
                    self.pos += 1;
                    match kw.as_str() {
                        "if" => out.push(self.parse_if(&toks[1..])?),
                        "for" => out.push(self.parse_for(&toks[1..])?),
                        "set" => out.push(self.parse_set(&toks[1..])?),
                        "macro" => out.push(Stmt::Macro(self.parse_macro(&toks[1..])?)),
                        "generation" => {
                            if toks.len() > 1 {
                                return Err(perr("{% generation %} takes no arguments"));
                            }
                            let (body, end) = self.parse_until(&["endgeneration"])?;
                            if end.as_deref() != Some("endgeneration") {
                                return Err(perr(
                                    "unclosed {% generation %} (expected {% endgeneration %})",
                                ));
                            }
                            self.consume_simple_end("endgeneration")?;
                            out.push(Stmt::Generation(body));
                        }
                        "do" => {
                            let mut ep = ExprParser::new(&toks[1..]);
                            let expr = ep.parse_expr(true)?;
                            ep.expect_end()?;
                            out.push(Stmt::Do(expr));
                        }
                        "break" => {
                            if toks.len() > 1 {
                                return Err(perr("{% break %} takes no arguments"));
                            }
                            out.push(Stmt::Break);
                        }
                        "continue" => {
                            if toks.len() > 1 {
                                return Err(perr("{% continue %} takes no arguments"));
                            }
                            out.push(Stmt::Continue);
                        }
                        other => {
                            return Err(perr(format!(
                                "unsupported statement tag '{{% {other} %}}'"
                            )));
                        }
                    }
                }
            }
        }
        if !end_keywords.is_empty() {
            return Err(perr(format!(
                "unexpected end of template (expected one of: {})",
                end_keywords.join(", ")
            )));
        }
        Ok((out, None))
    }

    fn consume_simple_end(&mut self, kw: &str) -> Result<()> {
        let Some(Piece::Stmt(toks)) = self.pieces.get(self.pos) else {
            return Err(perr(format!("expected '{{% {kw} %}}'")));
        };
        if toks.len() > 2 || (toks.len() == 2 && !matches!(toks[1], Tok::Ident(_))) {
            return Err(perr(format!("unexpected tokens in '{{% {kw} %}}'")));
        }
        self.pos += 1;
        Ok(())
    }

    fn parse_if(&mut self, cond_toks: &[Tok]) -> Result<Stmt> {
        let mut ep = ExprParser::new(cond_toks);
        let first_cond = ep.parse_expr(true)?;
        ep.expect_end()?;

        let mut branches = Vec::new();
        let mut cur_cond = first_cond;
        loop {
            let (body, stop) = self.parse_until(&["elif", "else", "endif"])?;
            branches.push((cur_cond, body));
            match stop.as_deref() {
                Some("elif") => {
                    let Some(Piece::Stmt(toks)) = self.pieces.get(self.pos) else {
                        return Err(perr("expected elif"));
                    };
                    self.pos += 1;
                    let mut ep2 = ExprParser::new(&toks[1..]);
                    cur_cond = ep2.parse_expr(true)?;
                    ep2.expect_end()?;
                }
                Some("else") => {
                    self.consume_simple_end("else")?;
                    let (else_body, end_if) = self.parse_until(&["endif"])?;
                    if end_if.as_deref() != Some("endif") {
                        return Err(perr("expected {% endif %}"));
                    }
                    self.consume_simple_end("endif")?;
                    return Ok(Stmt::If { branches, else_body });
                }
                Some("endif") => {
                    self.consume_simple_end("endif")?;
                    return Ok(Stmt::If { branches, else_body: Vec::new() });
                }
                _ => return Err(perr("unclosed {% if %} block")),
            }
        }
    }

    fn parse_for(&mut self, head_toks: &[Tok]) -> Result<Stmt> {
        let mut ep = ExprParser::new(head_toks);
        let first_name = ep.expect_ident()?;
        let target = if ep.eat(&Tok::Comma) {
            let mut names = vec![first_name, ep.expect_ident()?];
            while ep.eat(&Tok::Comma) {
                names.push(ep.expect_ident()?);
            }
            AssignTarget::Tuple(names)
        } else {
            AssignTarget::Var(first_name)
        };
        if !ep.eat_kw("in") {
            return Err(perr("expected 'in' in {% for %} tag"));
        }
        let iter = ep.parse_tuple_or_expr(false)?;
        if ep.eat_kw("recursive") {
            return Err(perr("{% for ... recursive %} is not supported"));
        }
        let filter = if ep.eat_kw("if") {
            Some(ep.parse_expr(true)?)
        } else {
            None
        };
        ep.expect_end()?;

        let (body, stop) = self.parse_until(&["else", "endfor"])?;
        let else_body = match stop.as_deref() {
            Some("else") => {
                self.consume_simple_end("else")?;
                let (eb, end) = self.parse_until(&["endfor"])?;
                if end.as_deref() != Some("endfor") {
                    return Err(perr("expected {% endfor %}"));
                }
                self.consume_simple_end("endfor")?;
                eb
            }
            Some("endfor") => {
                self.consume_simple_end("endfor")?;
                Vec::new()
            }
            _ => return Err(perr("unclosed {% for %} block")),
        };
        Ok(Stmt::For { target, iter, filter, body, else_body })
    }

    fn parse_set(&mut self, toks: &[Tok]) -> Result<Stmt> {
        let mut ep = ExprParser::new(toks);
        let first = ep.expect_ident()?;

        if ep.eat(&Tok::Dot) {
            let field = ep.expect_ident()?;
            if !ep.eat(&Tok::Assign) {
                return Err(perr("expected '=' in {% set ns.attr = ... %}"));
            }
            let value = ep.parse_tuple_or_expr(true)?;
            ep.expect_end()?;
            return Ok(Stmt::Set {
                target: AssignTarget::Attr { obj: first, field },
                value,
            });
        }

        if ep.eat(&Tok::Comma) {
            let mut names = vec![first, ep.expect_ident()?];
            while ep.eat(&Tok::Comma) {
                names.push(ep.expect_ident()?);
            }
            if !ep.eat(&Tok::Assign) {
                return Err(perr("expected '=' in tuple {% set %}"));
            }
            let value = ep.parse_tuple_or_expr(true)?;
            ep.expect_end()?;
            return Ok(Stmt::Set {
                target: AssignTarget::Tuple(names),
                value,
            });
        }

        if ep.eat(&Tok::Assign) {
            let value = ep.parse_tuple_or_expr(true)?;
            ep.expect_end()?;
            return Ok(Stmt::Set {
                target: AssignTarget::Var(first),
                value,
            });
        }

        let mut filters = Vec::new();
        while ep.eat(&Tok::Pipe) {
            let fname = ep.expect_ident()?;
            let args = if ep.peek() == Some(&Tok::LParen) {
                ep.parse_call_args()?
            } else {
                CallArgs::default()
            };
            filters.push((fname, args));
        }
        ep.expect_end()?;
        let (body, end) = self.parse_until(&["endset"])?;
        if end.as_deref() != Some("endset") {
            return Err(perr("unclosed block {% set %} (expected {% endset %})"));
        }
        self.consume_simple_end("endset")?;
        Ok(Stmt::SetBlock { name: first, filters, body })
    }

    fn parse_macro(&mut self, toks: &[Tok]) -> Result<MacroDef> {
        let mut ep = ExprParser::new(toks);
        let name = ep.expect_ident()?;
        if !ep.eat(&Tok::LParen) {
            return Err(perr("expected '(' after macro name"));
        }
        let mut params = Vec::new();
        if !ep.eat(&Tok::RParen) {
            loop {
                let pname = ep.expect_ident()?;
                let default = if ep.eat(&Tok::Assign) {
                    Some(ep.parse_expr(true)?)
                } else {
                    None
                };
                params.push(MacroParam { name: pname, default });
                if ep.eat(&Tok::Comma) {
                    if ep.eat(&Tok::RParen) {
                        break;
                    }
                } else {
                    ep.expect(&Tok::RParen)?;
                    break;
                }
            }
        }
        ep.expect_end()?;
        let (body, end) = self.parse_until(&["endmacro"])?;
        if end.as_deref() != Some("endmacro") {
            return Err(perr("unclosed {% macro %} (expected {% endmacro %})"));
        }
        self.consume_simple_end("endmacro")?;
        Ok(MacroDef { name, params, body })
    }
}
