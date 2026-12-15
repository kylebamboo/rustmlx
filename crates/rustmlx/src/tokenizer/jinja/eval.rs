//! Tree-walk evaluator for parsed Jinja2 chat template ASTs.

use super::ast::{
    AssignTarget, BinOp, CallArgs, Expr, MacroDef, Stmt, UnaryOp,
};
use super::builtins::{EvalArgs, apply_filter, apply_test};
use super::methods::{call_builtin, call_method};
use super::value::{BuiltinFn, Value};
use crate::{Error, Result};
use std::cmp::Ordering;
use std::collections::HashMap;

const MAX_OUTPUT_BYTES: usize = 32 * 1024 * 1024;
const MAX_MACRO_DEPTH: usize = 64;
const MAX_EVAL_STEPS: usize = 5_000_000;

fn rerr(msg: impl Into<String>) -> Error {
    Error::InvalidArgument(format!("chat_template: {}", msg.into()))
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum Flow {
    Next,
    Break,
    Continue,
}

struct Frame {
    scopes: Vec<HashMap<String, Value>>,
}

pub struct Evaluator {
    globals: HashMap<String, Value>,
    macros: HashMap<String, MacroDef>,
    frames: Vec<Frame>,
    steps: usize,
}

impl Evaluator {
    pub fn new(context: HashMap<String, Value>, stmts: &[Stmt]) -> Self {
        let mut globals = HashMap::new();
        globals.insert("range".into(), Value::Builtin(BuiltinFn::Range));
        globals.insert("namespace".into(), Value::Builtin(BuiltinFn::Namespace));
        globals.insert("dict".into(), Value::Builtin(BuiltinFn::Dict));
        globals.insert(
            "raise_exception".into(),
            Value::Builtin(BuiltinFn::RaiseException),
        );
        globals.insert(
            "strftime_now".into(),
            Value::Builtin(BuiltinFn::StrftimeNow),
        );

        let mut macros = HashMap::new();
        for s in stmts {
            if let Stmt::Macro(m) = s {
                macros.insert(m.name.clone(), m.clone());
            }
        }

        Self {
            globals,
            macros,
            frames: vec![Frame { scopes: vec![context] }],
            steps: 0,
        }
    }

    fn tick(&mut self) -> Result<()> {
        self.steps += 1;
        if self.steps > MAX_EVAL_STEPS {
            return Err(rerr("template evaluation exceeded step limit"));
        }
        Ok(())
    }

    fn push_out(out: &mut String, text: &str) -> Result<()> {
        if out.len().saturating_add(text.len()) > MAX_OUTPUT_BYTES {
            return Err(rerr("rendered chat_template exceeded 32 MiB limit"));
        }
        out.push_str(text);
        Ok(())
    }

    fn lookup(&self, name: &str) -> Value {
        if let Some(frame) = self.frames.last() {
            for scope in frame.scopes.iter().rev() {
                if let Some(v) = scope.get(name) {
                    return v.clone();
                }
            }
        }
        if self.frames.len() > 1
            && let Some(root_scope) = self.frames[0].scopes.first()
            && let Some(v) = root_scope.get(name)
        {
            return v.clone();
        }
        if let Some(v) = self.globals.get(name) {
            return v.clone();
        }
        Value::Undefined
    }

    fn set_var(&mut self, name: String, val: Value) {
        if let Some(frame) = self.frames.last_mut()
            && let Some(scope) = frame.scopes.last_mut()
        {
            scope.insert(name, val);
        }
    }

    fn assign(&mut self, target: &AssignTarget, val: Value) -> Result<()> {
        match target {
            AssignTarget::Var(name) => {
                self.set_var(name.clone(), val);
                Ok(())
            }
            AssignTarget::Tuple(names) => {
                let items = val.iter_items()?;
                if items.len() != names.len() {
                    return Err(rerr(format!(
                        "cannot unpack {} values into {} variables",
                        items.len(),
                        names.len()
                    )));
                }
                for (n, v) in names.iter().zip(items) {
                    self.set_var(n.clone(), v);
                }
                Ok(())
            }
            AssignTarget::Attr { obj, field } => {
                let target_obj = self.lookup(obj);
                match target_obj {
                    Value::Namespace(ns) => {
                        let mut borrowed = ns.borrow_mut();
                        if let Some((_, slot)) = borrowed.iter_mut().find(|(k, _)| k == field) {
                            *slot = val;
                        } else {
                            borrowed.push((field.clone(), val));
                        }
                        Ok(())
                    }
                    other => Err(rerr(format!(
                        "cannot set attribute '{field}' on non-namespace '{}' ('{obj}')",
                        other.type_name()
                    ))),
                }
            }
        }
    }

    pub fn exec_block(&mut self, stmts: &[Stmt], out: &mut String) -> Result<()> {
        let _ = self.exec_stmts(stmts, out)?;
        Ok(())
    }

    fn exec_stmts(&mut self, stmts: &[Stmt], out: &mut String) -> Result<Flow> {
        for stmt in stmts {
            self.tick()?;
            match stmt {
                Stmt::Raw(s) => Self::push_out(out, s)?,
                Stmt::Output(expr) => {
                    let v = self.eval_expr(expr)?;
                    if !v.is_undefined() {
                        Self::push_out(out, &v.render())?;
                    }
                }
                Stmt::If { branches, else_body } => {
                    let mut matched = false;
                    for (cond, body) in branches {
                        if self.eval_expr(cond)?.is_truthy() {
                            matched = true;
                            let flow = self.exec_stmts(body, out)?;
                            if flow != Flow::Next {
                                return Ok(flow);
                            }
                            break;
                        }
                    }
                    if !matched && !else_body.is_empty() {
                        let flow = self.exec_stmts(else_body, out)?;
                        if flow != Flow::Next {
                            return Ok(flow);
                        }
                    }
                }
                Stmt::For {
                    target,
                    iter,
                    filter,
                    body,
                    else_body,
                } => {
                    let raw_items = self.eval_expr(iter)?.iter_items()?;
                    if let Some(frame) = self.frames.last_mut() {
                        frame.scopes.push(HashMap::new());
                    }
                    let items = if let Some(fexpr) = filter {
                        let mut kept = Vec::with_capacity(raw_items.len());
                        for item in raw_items {
                            self.assign(target, item.clone())?;
                            if self.eval_expr(fexpr)?.is_truthy() {
                                kept.push(item);
                            }
                        }
                        kept
                    } else {
                        raw_items
                    };

                    if items.is_empty() {
                        if let Some(frame) = self.frames.last_mut() {
                            frame.scopes.pop();
                        }
                        if !else_body.is_empty() {
                            let flow = self.exec_stmts(else_body, out)?;
                            if flow != Flow::Next {
                                return Ok(flow);
                            }
                        }
                    } else {
                        let total = items.len();
                        let mut loop_res = Ok(());
                        for idx in 0..total {
                            if let Some(frame) = self.frames.last_mut()
                                && let Some(scope) = frame.scopes.last_mut()
                            {
                                scope.clear();
                            }
                            let prev = if idx > 0 {
                                items[idx - 1].clone()
                            } else {
                                Value::Undefined
                            };
                            let next = if idx + 1 < total {
                                items[idx + 1].clone()
                            } else {
                                Value::Undefined
                            };
                            let loop_obj = build_loop_map(idx, total, prev, next);
                            self.set_var("loop".into(), loop_obj);
                            if let Err(e) = self.assign(target, items[idx].clone()) {
                                loop_res = Err(e);
                                break;
                            }
                            match self.exec_stmts(body, out) {
                                Ok(Flow::Next | Flow::Continue) => {}
                                Ok(Flow::Break) => break,
                                Err(e) => {
                                    loop_res = Err(e);
                                    break;
                                }
                            }
                        }
                        if let Some(frame) = self.frames.last_mut() {
                            frame.scopes.pop();
                        }
                        loop_res?;
                    }
                }
                Stmt::Set { target, value } => {
                    let v = self.eval_expr(value)?;
                    self.assign(target, v)?;
                }
                Stmt::SetBlock { name, filters, body } => {
                    let mut captured = String::new();
                    let flow = self.exec_stmts(body, &mut captured)?;
                    let mut val = Value::Str(captured);
                    for (fname, fargs) in filters {
                        let eargs = self.eval_args(fargs)?;
                        val = apply_filter(fname, val, &eargs)?;
                    }
                    self.set_var(name.clone(), val);
                    if flow != Flow::Next {
                        return Ok(flow);
                    }
                }
                Stmt::Macro(m) => {
                    self.macros.insert(m.name.clone(), m.clone());
                }
                Stmt::Generation(body) => {
                    let flow = self.exec_stmts(body, out)?;
                    if flow != Flow::Next {
                        return Ok(flow);
                    }
                }
                Stmt::Do(expr) => {
                    let _ = self.eval_expr(expr)?;
                }
                Stmt::Break => return Ok(Flow::Break),
                Stmt::Continue => return Ok(Flow::Continue),
            }
        }
        Ok(Flow::Next)
    }

    fn eval_args(&mut self, args: &CallArgs) -> Result<EvalArgs> {
        let mut pos = Vec::with_capacity(args.pos.len());
        for p in &args.pos {
            pos.push(self.eval_expr(p)?);
        }
        let mut kwargs = Vec::with_capacity(args.kwargs.len());
        for (k, v) in &args.kwargs {
            kwargs.push((k.clone(), self.eval_expr(v)?));
        }
        Ok(EvalArgs { pos, kwargs })
    }

    fn call_macro(&mut self, mac: &MacroDef, args: &EvalArgs) -> Result<Value> {
        if self.frames.len() >= MAX_MACRO_DEPTH {
            return Err(rerr(format!(
                "macro '{}' exceeded maximum recursion depth ({MAX_MACRO_DEPTH})",
                mac.name
            )));
        }
        let mut locals = HashMap::new();
        let mut extra_pos = Vec::new();
        for (i, v) in args.pos.iter().enumerate() {
            if let Some(p) = mac.params.get(i) {
                locals.insert(p.name.clone(), v.clone());
            } else {
                extra_pos.push(v.clone());
            }
        }
        let mut extra_kw = Vec::new();
        for (k, v) in &args.kwargs {
            if mac.params.iter().any(|p| &p.name == k) {
                locals.insert(k.clone(), v.clone());
            } else {
                extra_kw.push((k.clone(), v.clone()));
            }
        }
        for p in &mac.params {
            if !locals.contains_key(&p.name) {
                let def = match &p.default {
                    Some(dexpr) => self.eval_expr(dexpr)?,
                    None => Value::Undefined,
                };
                locals.insert(p.name.clone(), def);
            }
        }
        locals.insert("varargs".into(), Value::Tuple(extra_pos));
        locals.insert("kwargs".into(), Value::Map(extra_kw));

        self.frames.push(Frame { scopes: vec![locals] });
        let mut captured = String::new();
        let res = self.exec_stmts(&mac.body, &mut captured);
        self.frames.pop();
        res?;
        Ok(Value::Str(captured))
    }

    fn eval_expr(&mut self, expr: &Expr) -> Result<Value> {
        self.tick()?;
        match expr {
            Expr::None => Ok(Value::None),
            Expr::Bool(b) => Ok(Value::Bool(*b)),
            Expr::Int(i) => Ok(Value::Int(*i)),
            Expr::Float(f) => Ok(Value::Float(*f)),
            Expr::Str(s) => Ok(Value::Str(s.clone())),
            Expr::Ident(name) => Ok(self.lookup(name)),
            Expr::List(items) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    out.push(self.eval_expr(item)?);
                }
                Ok(Value::List(out))
            }
            Expr::Tuple(items) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    out.push(self.eval_expr(item)?);
                }
                Ok(Value::Tuple(out))
            }
            Expr::Map(pairs) => {
                let mut entries = Vec::with_capacity(pairs.len());
                for (kexpr, vexpr) in pairs {
                    let k = self.eval_expr(kexpr)?.render();
                    let v = self.eval_expr(vexpr)?;
                    if let Some((_, slot)) = entries.iter_mut().find(|(ek, _)| ek == &k) {
                        *slot = v;
                    } else {
                        entries.push((k, v));
                    }
                }
                Ok(Value::Map(entries))
            }
            Expr::Unary(op, inner) => {
                let v = self.eval_expr(inner)?;
                match op {
                    UnaryOp::Not => Ok(Value::Bool(!v.is_truthy())),
                    UnaryOp::Neg => match v {
                        Value::Int(i) => Ok(Value::Int(i.wrapping_neg())),
                        Value::Float(f) => Ok(Value::Float(-f)),
                        other => Err(rerr(format!("bad operand type for unary -: '{}'", other.type_name()))),
                    },
                    UnaryOp::Pos => match v {
                        Value::Int(_) | Value::Float(_) => Ok(v),
                        other => Err(rerr(format!("bad operand type for unary +: '{}'", other.type_name()))),
                    },
                }
            }
            Expr::Binary(BinOp::And, lhs, rhs) => {
                let l = self.eval_expr(lhs)?;
                if !l.is_truthy() { Ok(l) } else { self.eval_expr(rhs) }
            }
            Expr::Binary(BinOp::Or, lhs, rhs) => {
                let l = self.eval_expr(lhs)?;
                if l.is_truthy() { Ok(l) } else { self.eval_expr(rhs) }
            }
            Expr::Binary(op, lhs, rhs) => {
                let l = self.eval_expr(lhs)?;
                let r = self.eval_expr(rhs)?;
                eval_binop(*op, l, r)
            }
            Expr::Ternary {
                cond,
                then_expr,
                else_expr,
            } => {
                if self.eval_expr(cond)?.is_truthy() {
                    self.eval_expr(then_expr)
                } else if let Some(eb) = else_expr {
                    self.eval_expr(eb)
                } else {
                    Ok(Value::Str(String::new()))
                }
            }
            Expr::Attr(target, field) => {
                let obj = self.eval_expr(target)?;
                Ok(obj.get_attr(field))
            }
            Expr::Index(target, idx_expr) => {
                let obj = self.eval_expr(target)?;
                let key = self.eval_expr(idx_expr)?;
                Ok(obj.get_item(&key))
            }
            Expr::Slice {
                target,
                start,
                stop,
                step,
            } => {
                let obj = self.eval_expr(target)?;
                let parse_bound = |opt: &Option<Box<Expr>>, ev: &mut Self| -> Result<Option<i64>> {
                    match opt {
                        None => Ok(None),
                        Some(e) => match ev.eval_expr(e)? {
                            Value::None => Ok(None),
                            v => v
                                .as_i64()
                                .map(Some)
                                .ok_or_else(|| rerr("slice indices must be integers or None")),
                        },
                    }
                };
                let s0 = parse_bound(start, self)?;
                let s1 = parse_bound(stop, self)?;
                let st = parse_bound(step, self)?;
                obj.slice(s0, s1, st)
            }
            Expr::Call(callee, args) => {
                let eargs = self.eval_args(args)?;
                if let Expr::Ident(name) = callee.as_ref()
                    && let Some(mac) = self.macros.get(name).cloned()
                {
                    return self.call_macro(&mac, &eargs);
                }
                let fn_val = self.eval_expr(callee)?;
                match fn_val {
                    Value::Builtin(bf) => call_builtin(&bf, &eargs),
                    other => Err(rerr(format!("'{}' object is not callable", other.type_name()))),
                }
            }
            Expr::MethodCall {
                target,
                method,
                args,
            } => {
                let obj = self.eval_expr(target)?;
                let eargs = self.eval_args(args)?;
                if let Value::Builtin(bf) = obj.get_attr(method) {
                    return call_builtin(&bf, &eargs);
                }
                call_method(&obj, method, &eargs)
            }
            Expr::Filter { expr, name, args } => {
                let val = self.eval_expr(expr)?;
                let eargs = self.eval_args(args)?;
                apply_filter(name, val, &eargs)
            }
            Expr::Test {
                expr,
                negated,
                name,
                args,
            } => {
                let val = self.eval_expr(expr)?;
                let eargs = self.eval_args(args)?;
                let ok = if name == "callable" {
                    matches!(val, Value::Builtin(_))
                        || matches!(expr.as_ref(), Expr::Ident(id) if self.macros.contains_key(id))
                } else {
                    apply_test(name, &val, &eargs)?
                };
                Ok(Value::Bool(if *negated { !ok } else { ok }))
            }
        }
    }
}

fn build_loop_map(idx: usize, total: usize, prev: Value, next: Value) -> Value {
    let i0 = idx as i64;
    let len = total as i64;
    Value::Map(vec![
        ("index".into(), Value::Int(i0 + 1)),
        ("index0".into(), Value::Int(i0)),
        ("revindex".into(), Value::Int(len - i0)),
        ("revindex0".into(), Value::Int(len - i0 - 1)),
        ("first".into(), Value::Bool(idx == 0)),
        ("last".into(), Value::Bool(idx + 1 == total)),
        ("length".into(), Value::Int(len)),
        ("previtem".into(), prev),
        ("nextitem".into(), next),
        ("cycle".into(), Value::Builtin(BuiltinFn::LoopCycle(idx))),
    ])
}

fn py_divmod(a: i64, b: i64) -> (i64, i64) {
    let q = a / b;
    let r = a % b;
    if (r != 0) && ((r < 0) != (b < 0)) {
        (q - 1, r + b)
    } else {
        (q, r)
    }
}

fn eval_binop(op: BinOp, l: Value, r: Value) -> Result<Value> {
    match op {
        BinOp::Concat => Ok(Value::Str(format!("{}{}", l.render(), r.render()))),
        BinOp::Eq => Ok(Value::Bool(l.equals(&r))),
        BinOp::Ne => Ok(Value::Bool(!l.equals(&r))),
        BinOp::Lt => Ok(Value::Bool(l.compare(&r)? == Ordering::Less)),
        BinOp::Le => Ok(Value::Bool(l.compare(&r)? != Ordering::Greater)),
        BinOp::Gt => Ok(Value::Bool(l.compare(&r)? == Ordering::Greater)),
        BinOp::Ge => Ok(Value::Bool(l.compare(&r)? != Ordering::Less)),
        BinOp::In => Ok(Value::Bool(r.contains(&l)?)),
        BinOp::NotIn => Ok(Value::Bool(!r.contains(&l)?)),
        BinOp::Add => match (l, r) {
            (Value::Int(a), Value::Int(b)) => Ok(Value::Int(a.saturating_add(b))),
            (Value::Str(a), Value::Str(b)) => Ok(Value::Str(a + &b)),
            (Value::List(mut a), Value::List(b)) => {
                a.extend(b);
                Ok(Value::List(a))
            }
            (Value::Tuple(mut a), Value::Tuple(b)) => {
                a.extend(b);
                Ok(Value::Tuple(a))
            }
            (a, b) => match (a.as_f64(), b.as_f64()) {
                (Some(fa), Some(fb)) => Ok(Value::Float(fa + fb)),
                _ => Err(rerr(format!(
                    "unsupported operand types for +: '{}' and '{}'",
                    a.type_name(),
                    b.type_name()
                ))),
            },
        },
        BinOp::Sub => match (l, r) {
            (Value::Int(a), Value::Int(b)) => Ok(Value::Int(a.saturating_sub(b))),
            (a, b) => match (a.as_f64(), b.as_f64()) {
                (Some(fa), Some(fb)) => Ok(Value::Float(fa - fb)),
                _ => Err(rerr(format!(
                    "unsupported operand types for -: '{}' and '{}'",
                    a.type_name(),
                    b.type_name()
                ))),
            },
        },
        BinOp::Mul => match (l, r) {
            (Value::Int(a), Value::Int(b)) => Ok(Value::Int(a.saturating_mul(b))),
            (Value::Str(s), Value::Int(n)) | (Value::Int(n), Value::Str(s)) => {
                let cnt = n.max(0) as usize;
                if s.len().saturating_mul(cnt) > MAX_OUTPUT_BYTES {
                    return Err(rerr("string multiplication exceeds 32 MiB limit"));
                }
                Ok(Value::Str(s.repeat(cnt)))
            }
            (Value::List(v), Value::Int(n)) | (Value::Int(n), Value::List(v)) => {
                let cnt = n.max(0) as usize;
                let mut out = Vec::with_capacity(v.len().saturating_mul(cnt).min(262_144));
                for _ in 0..cnt {
                    out.extend(v.iter().cloned());
                }
                Ok(Value::List(out))
            }
            (a, b) => match (a.as_f64(), b.as_f64()) {
                (Some(fa), Some(fb)) => Ok(Value::Float(fa * fb)),
                _ => Err(rerr(format!(
                    "unsupported operand types for *: '{}' and '{}'",
                    a.type_name(),
                    b.type_name()
                ))),
            },
        },
        BinOp::Div => match (l.as_f64(), r.as_f64()) {
            (Some(_), Some(0.0)) => Err(rerr("division by zero")),
            (Some(fa), Some(fb)) => Ok(Value::Float(fa / fb)),
            _ => Err(rerr("unsupported operand types for /")),
        },
        BinOp::FloorDiv => match (&l, &r) {
            (Value::Int(a), Value::Int(b)) => {
                if *b == 0 {
                    return Err(rerr("integer division by zero"));
                }
                Ok(Value::Int(py_divmod(*a, *b).0))
            }
            _ => match (l.as_f64(), r.as_f64()) {
                (Some(_), Some(0.0)) => Err(rerr("floor division by zero")),
                (Some(fa), Some(fb)) => Ok(Value::Float((fa / fb).floor())),
                _ => Err(rerr("unsupported operand types for //")),
            },
        },
        BinOp::Mod => match (&l, &r) {
            (Value::Str(fmt), rhs) => {
                let args = match rhs {
                    Value::Tuple(v) => v.clone(),
                    other => vec![other.clone()],
                };
                apply_filter("format", Value::Str(fmt.clone()), &EvalArgs { pos: args, kwargs: Vec::new() })
            }
            (Value::Int(a), Value::Int(b)) => {
                if *b == 0 {
                    return Err(rerr("modulo by zero"));
                }
                Ok(Value::Int(py_divmod(*a, *b).1))
            }
            _ => match (l.as_f64(), r.as_f64()) {
                (Some(_), Some(0.0)) => Err(rerr("modulo by zero")),
                (Some(fa), Some(fb)) => Ok(Value::Float(fa.rem_euclid(fb))),
                _ => Err(rerr("unsupported operand types for %")),
            },
        },
        BinOp::Pow => match (&l, &r) {
            (Value::Int(a), Value::Int(b)) if *b >= 0 && *b <= 62 => {
                Ok(Value::Int(a.saturating_pow(*b as u32)))
            }
            _ => match (l.as_f64(), r.as_f64()) {
                (Some(fa), Some(fb)) => Ok(Value::Float(fa.powf(fb))),
                _ => Err(rerr("unsupported operand types for **")),
            },
        },
        BinOp::And | BinOp::Or => Err(rerr("internal logical op")),
    }
}
