//! 11-precedence recursive-descent expression parser for Jinja2 chat templates.

use super::ast::{BinOp, CallArgs, Expr, UnaryOp};
use super::lexer::Tok;
use super::parser::perr;
use crate::Result;

pub(super) struct ExprParser<'a> {
    toks: &'a [Tok],
    pos: usize,
}

impl<'a> ExprParser<'a> {
    pub fn new(toks: &'a [Tok]) -> Self {
        Self { toks, pos: 0 }
    }

    pub fn peek(&self) -> Option<&'a Tok> {
        self.toks.get(self.pos)
    }

    fn peek_n(&self, offset: usize) -> Option<&'a Tok> {
        self.toks.get(self.pos + offset)
    }

    pub fn eat(&mut self, want: &Tok) -> bool {
        if self.peek() == Some(want) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    pub fn eat_kw(&mut self, kw: &str) -> bool {
        if matches!(self.peek(), Some(Tok::Ident(s)) if s == kw) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    pub fn expect(&mut self, want: &Tok) -> Result<()> {
        if self.eat(want) {
            Ok(())
        } else {
            Err(perr(format!("expected {want:?}, got {:?}", self.peek())))
        }
    }

    pub fn expect_ident(&mut self) -> Result<String> {
        match self.peek() {
            Some(Tok::Ident(s)) => {
                let out = s.clone();
                self.pos += 1;
                Ok(out)
            }
            other => Err(perr(format!("expected identifier, got {other:?}"))),
        }
    }

    pub fn expect_end(&self) -> Result<()> {
        if self.pos == self.toks.len() {
            Ok(())
        } else {
            Err(perr(format!(
                "unexpected trailing token {:?}",
                self.toks.get(self.pos)
            )))
        }
    }

    /// Top-level expression or unparenthesized comma-separated tuple (`a, b`).
    pub fn parse_tuple_or_expr(&mut self, allow_cond: bool) -> Result<Expr> {
        let first = self.parse_expr(allow_cond)?;
        if self.eat(&Tok::Comma) {
            let mut items = vec![first];
            if self.pos < self.toks.len()
                && !matches!(self.peek(), Some(Tok::RParen | Tok::RBracket))
                && !(!allow_cond && matches!(self.peek(), Some(Tok::Ident(s)) if s == "if"))
            {
                items.push(self.parse_expr(allow_cond)?);
                while self.eat(&Tok::Comma) {
                    if self.pos >= self.toks.len() {
                        break;
                    }
                    items.push(self.parse_expr(allow_cond)?);
                }
            }
            Ok(Expr::Tuple(items))
        } else {
            Ok(first)
        }
    }

    /// Level 11: Ternary `then_expr if cond [else else_expr]`.
    pub fn parse_expr(&mut self, allow_cond: bool) -> Result<Expr> {
        let expr = self.parse_or()?;
        if allow_cond && self.eat_kw("if") {
            let cond = self.parse_or()?;
            let else_expr = if self.eat_kw("else") {
                Some(Box::new(self.parse_expr(true)?))
            } else {
                None
            };
            Ok(Expr::Ternary {
                cond: Box::new(cond),
                then_expr: Box::new(expr),
                else_expr,
            })
        } else {
            Ok(expr)
        }
    }

    /// Level 10: `or`.
    fn parse_or(&mut self) -> Result<Expr> {
        let mut left = self.parse_and()?;
        while self.eat_kw("or") {
            let right = self.parse_and()?;
            left = Expr::Binary(BinOp::Or, Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    /// Level 9: `and`.
    fn parse_and(&mut self) -> Result<Expr> {
        let mut left = self.parse_not()?;
        while self.eat_kw("and") {
            let right = self.parse_not()?;
            left = Expr::Binary(BinOp::And, Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    /// Level 8: `not` (looser than `is` and `in`, so `not x is defined` == `not (x is defined)`).
    fn parse_not(&mut self) -> Result<Expr> {
        if self.eat_kw("not") {
            let inner = self.parse_not()?;
            Ok(Expr::Unary(UnaryOp::Not, Box::new(inner)))
        } else {
            self.parse_compare()
        }
    }

    /// Level 7: Comparisons (`==`, `!=`, `<`, `<=`, `>`, `>=`, `in`, `not in`, `is [not] test`).
    fn parse_compare(&mut self) -> Result<Expr> {
        let mut left = self.parse_add()?;
        loop {
            let op = if self.eat(&Tok::EqEq) {
                Some(BinOp::Eq)
            } else if self.eat(&Tok::BangEq) {
                Some(BinOp::Ne)
            } else if self.eat(&Tok::Lt) {
                Some(BinOp::Lt)
            } else if self.eat(&Tok::Le) {
                Some(BinOp::Le)
            } else if self.eat(&Tok::Gt) {
                Some(BinOp::Gt)
            } else if self.eat(&Tok::Ge) {
                Some(BinOp::Ge)
            } else if self.eat_kw("in") {
                Some(BinOp::In)
            } else if matches!(self.peek(), Some(Tok::Ident(s)) if s == "not")
                && matches!(self.peek_n(1), Some(Tok::Ident(s2)) if s2 == "in")
            {
                self.pos += 2;
                Some(BinOp::NotIn)
            } else {
                None
            };

            if let Some(bop) = op {
                let right = self.parse_add()?;
                left = Expr::Binary(bop, Box::new(left), Box::new(right));
                continue;
            }

            if self.eat_kw("is") {
                let negated = self.eat_kw("not");
                let name = match self.peek() {
                    Some(Tok::Ident(s)) => {
                        let out = s.clone();
                        self.pos += 1;
                        out
                    }
                    Some(Tok::EqEq) => {
                        self.pos += 1;
                        "equalto".into()
                    }
                    Some(Tok::BangEq) => {
                        self.pos += 1;
                        "ne".into()
                    }
                    Some(Tok::Lt) => {
                        self.pos += 1;
                        "lt".into()
                    }
                    Some(Tok::Le) => {
                        self.pos += 1;
                        "le".into()
                    }
                    Some(Tok::Gt) => {
                        self.pos += 1;
                        "gt".into()
                    }
                    Some(Tok::Ge) => {
                        self.pos += 1;
                        "ge".into()
                    }
                    other => {
                        return Err(perr(format!("expected test name after 'is', got {other:?}")));
                    }
                };
                let args = if self.peek() == Some(&Tok::LParen) {
                    self.parse_call_args()?
                } else if matches!(
                    name.as_str(),
                    "equalto" | "sameas" | "divisibleby" | "ne" | "lt" | "le" | "gt" | "ge" | "in"
                ) {
                    let arg = self.parse_add()?;
                    CallArgs { pos: vec![arg], kwargs: Vec::new() }
                } else {
                    CallArgs::default()
                };
                left = Expr::Test {
                    expr: Box::new(left),
                    negated,
                    name,
                    args,
                };
                continue;
            }
            break;
        }
        Ok(left)
    }

    /// Level 6: `+`, `-`, `~`.
    fn parse_add(&mut self) -> Result<Expr> {
        let mut left = self.parse_mul()?;
        loop {
            let op = if self.eat(&Tok::Plus) {
                BinOp::Add
            } else if self.eat(&Tok::Minus) {
                BinOp::Sub
            } else if self.eat(&Tok::Tilde) {
                BinOp::Concat
            } else {
                break;
            };
            let right = self.parse_mul()?;
            left = Expr::Binary(op, Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    /// Level 5: `*`, `/`, `//`, `%`.
    fn parse_mul(&mut self) -> Result<Expr> {
        let mut left = self.parse_pow()?;
        loop {
            let op = if self.eat(&Tok::Star) {
                BinOp::Mul
            } else if self.eat(&Tok::Slash) {
                BinOp::Div
            } else if self.eat(&Tok::SlashSlash) {
                BinOp::FloorDiv
            } else if self.eat(&Tok::Percent) {
                BinOp::Mod
            } else {
                break;
            };
            let right = self.parse_pow()?;
            left = Expr::Binary(op, Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    /// Level 4: `**` (right-associative).
    fn parse_pow(&mut self) -> Result<Expr> {
        let base = self.parse_unary(true)?;
        if self.eat(&Tok::StarStar) {
            let exp = self.parse_pow()?;
            Ok(Expr::Binary(BinOp::Pow, Box::new(base), Box::new(exp)))
        } else {
            Ok(base)
        }
    }

    /// Levels 3 & 2: Unary `+` / `-` and filter chain `| name[(args)]`.
    fn parse_unary(&mut self, with_filter: bool) -> Result<Expr> {
        let mut expr = if self.eat(&Tok::Minus) {
            Expr::Unary(UnaryOp::Neg, Box::new(self.parse_unary(false)?))
        } else if self.eat(&Tok::Plus) {
            Expr::Unary(UnaryOp::Pos, Box::new(self.parse_unary(false)?))
        } else {
            let primary = self.parse_primary()?;
            self.parse_postfix(primary)?
        };
        if with_filter {
            expr = self.parse_filters(expr)?;
        }
        Ok(expr)
    }

    fn parse_filters(&mut self, mut expr: Expr) -> Result<Expr> {
        while self.eat(&Tok::Pipe) {
            let name = self.expect_ident()?;
            let args = if self.peek() == Some(&Tok::LParen) {
                self.parse_call_args()?
            } else {
                CallArgs::default()
            };
            expr = Expr::Filter {
                expr: Box::new(expr),
                name,
                args,
            };
        }
        Ok(expr)
    }

    /// Level 2: Postfix `.attr`, `.method(...)`, `[idx]`, `[start:stop:step]`, `(...)`.
    fn parse_postfix(&mut self, mut expr: Expr) -> Result<Expr> {
        loop {
            if self.eat(&Tok::Dot) {
                let field = match self.peek() {
                    Some(Tok::Ident(s)) => {
                        let out = s.clone();
                        self.pos += 1;
                        out
                    }
                    Some(Tok::Int(i)) => {
                        let idx = *i;
                        self.pos += 1;
                        expr = Expr::Index(Box::new(expr), Box::new(Expr::Int(idx)));
                        continue;
                    }
                    other => {
                        return Err(perr(format!(
                            "expected attribute name after '.', got {other:?}"
                        )));
                    }
                };
                if self.peek() == Some(&Tok::LParen) {
                    let args = self.parse_call_args()?;
                    expr = Expr::MethodCall {
                        target: Box::new(expr),
                        method: field,
                        args,
                    };
                } else {
                    expr = Expr::Attr(Box::new(expr), field);
                }
            } else if self.eat(&Tok::LBracket) {
                expr = self.parse_subscript(expr)?;
            } else if self.peek() == Some(&Tok::LParen) {
                let args = self.parse_call_args()?;
                expr = Expr::Call(Box::new(expr), args);
            } else {
                break;
            }
        }
        Ok(expr)
    }

    fn parse_subscript(&mut self, target: Expr) -> Result<Expr> {
        let mut is_slice = false;
        let start = if self.eat(&Tok::Colon) {
            is_slice = true;
            None
        } else {
            let e = self.parse_expr(true)?;
            if self.eat(&Tok::Colon) {
                is_slice = true;
            }
            Some(e)
        };

        if !is_slice {
            self.expect(&Tok::RBracket)?;
            let idx = start.ok_or_else(|| perr("empty subscript '[]'"))?;
            return Ok(Expr::Index(Box::new(target), Box::new(idx)));
        }

        let stop = if self.peek() == Some(&Tok::Colon) || self.peek() == Some(&Tok::RBracket) {
            None
        } else {
            Some(Box::new(self.parse_expr(true)?))
        };
        let step = if self.eat(&Tok::Colon) {
            if self.peek() == Some(&Tok::RBracket) {
                None
            } else {
                Some(Box::new(self.parse_expr(true)?))
            }
        } else {
            None
        };
        self.expect(&Tok::RBracket)?;
        Ok(Expr::Slice {
            target: Box::new(target),
            start: start.map(Box::new),
            stop,
            step,
        })
    }

    pub fn parse_call_args(&mut self) -> Result<CallArgs> {
        self.expect(&Tok::LParen)?;
        let mut args = CallArgs::default();
        if self.eat(&Tok::RParen) {
            return Ok(args);
        }
        loop {
            if let Some(Tok::Ident(k)) = self.peek()
                && self.peek_n(1) == Some(&Tok::Assign)
            {
                let key = k.clone();
                self.pos += 2;
                let val = self.parse_expr(true)?;
                args.kwargs.push((key, val));
            } else {
                if !args.kwargs.is_empty() {
                    return Err(perr("positional argument follows keyword argument"));
                }
                args.pos.push(self.parse_expr(true)?);
            }
            if self.eat(&Tok::Comma) {
                if self.eat(&Tok::RParen) {
                    break;
                }
            } else {
                self.expect(&Tok::RParen)?;
                break;
            }
        }
        Ok(args)
    }

    /// Level 1: Literals, identifiers, `(expr)` / `(a, b)`, `[...]`, `{k: v, ...}`.
    fn parse_primary(&mut self) -> Result<Expr> {
        match self.peek() {
            Some(Tok::Int(v)) => {
                let x = *v;
                self.pos += 1;
                Ok(Expr::Int(x))
            }
            Some(Tok::Float(v)) => {
                let x = *v;
                self.pos += 1;
                Ok(Expr::Float(x))
            }
            Some(Tok::Str(s)) => {
                let x = s.clone();
                self.pos += 1;
                Ok(Expr::Str(x))
            }
            Some(Tok::Ident(s)) => {
                let id = s.clone();
                self.pos += 1;
                match id.as_str() {
                    "true" | "True" => Ok(Expr::Bool(true)),
                    "false" | "False" => Ok(Expr::Bool(false)),
                    "none" | "None" => Ok(Expr::None),
                    _ => Ok(Expr::Ident(id)),
                }
            }
            Some(Tok::LParen) => {
                self.pos += 1;
                if self.eat(&Tok::RParen) {
                    return Ok(Expr::Tuple(Vec::new()));
                }
                let first = self.parse_expr(true)?;
                if self.eat(&Tok::Comma) {
                    let mut items = vec![first];
                    if !self.eat(&Tok::RParen) {
                        loop {
                            items.push(self.parse_expr(true)?);
                            if self.eat(&Tok::Comma) {
                                if self.eat(&Tok::RParen) {
                                    break;
                                }
                            } else {
                                self.expect(&Tok::RParen)?;
                                break;
                            }
                        }
                    }
                    Ok(Expr::Tuple(items))
                } else {
                    self.expect(&Tok::RParen)?;
                    Ok(first)
                }
            }
            Some(Tok::LBracket) => {
                self.pos += 1;
                let mut items = Vec::new();
                if !self.eat(&Tok::RBracket) {
                    loop {
                        items.push(self.parse_expr(true)?);
                        if self.eat(&Tok::Comma) {
                            if self.eat(&Tok::RBracket) {
                                break;
                            }
                        } else {
                            self.expect(&Tok::RBracket)?;
                            break;
                        }
                    }
                }
                Ok(Expr::List(items))
            }
            Some(Tok::LBrace) => {
                self.pos += 1;
                let mut pairs = Vec::new();
                if !self.eat(&Tok::RBrace) {
                    loop {
                        let k = self.parse_expr(true)?;
                        self.expect(&Tok::Colon)?;
                        let v = self.parse_expr(true)?;
                        pairs.push((k, v));
                        if self.eat(&Tok::Comma) {
                            if self.eat(&Tok::RBrace) {
                                break;
                            }
                        } else {
                            self.expect(&Tok::RBrace)?;
                            break;
                        }
                    }
                }
                Ok(Expr::Map(pairs))
            }
            other => Err(perr(format!("expected expression, got {other:?}"))),
        }
    }
}
