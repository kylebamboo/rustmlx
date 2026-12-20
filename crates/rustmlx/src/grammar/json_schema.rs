//! Fail-closed JSON Schema -> GBNF -> [`Grammar`] compiler for OpenAI `response_format`
//! (`json_object` and `json_schema`) and `strict: true` tool argument schemas
//! (`docs/FP_CONTRACT_GRAMMAR_MASK.md` §4.2).

use super::gbnf::compile_gbnf;
use super::pda::Grammar;
use crate::json::Json;
use crate::{Error, Result};
use std::collections::HashSet;
use std::fmt::Write as _;

/// Unsupported JSON Schema validation keywords that must fail closed rather than silently
/// under-constraining output (`docs/FP_CONTRACT_GRAMMAR_MASK.md` §4.2).
const UNSUPPORTED_KEYWORDS: &[&str] = &[
    "pattern",
    "format",
    "allOf",
    "not",
    "if",
    "then",
    "else",
    "patternProperties",
    "multipleOf",
    "uniqueItems",
    "minProperties",
    "maxProperties",
    "dependentRequired",
    "dependentSchemas",
    "contains",
    "unevaluatedProperties",
    "unevaluatedItems",
];

const BASE_JSON_GBNF: &str = r#"
ws ::= [ \t\n\r]{0,4}
json-char ::= [^"\\\x00-\x1f] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4})
json-string ::= "\"" json-char* "\""
json-int ::= "-"? ("0" | [1-9] [0-9]{0,18})
json-frac ::= "." [0-9]+
json-exp ::= [eE] [+-]? [0-9]+
json-number ::= json-int json-frac? json-exp?
json-bool ::= "true" | "false"
json-null ::= "null"
json-any ::= json-object | json-array | json-string | json-number | json-bool | json-null
json-array ::= "[" ws (json-any (ws "," ws json-any)* ws)? "]"
json-member ::= json-string ws ":" ws json-any
json-object ::= "{" ws (json-member (ws "," ws json-member)* ws)? "}"
"#;

/// Compile unconstrained `{"type": "json_object"}` grammar (any valid RFC 8259 JSON object).
pub fn compile_json_object_grammar() -> Result<Grammar> {
    let src = format!("root ::= ws json-object [ \\n]?\n{BASE_JSON_GBNF}");
    compile_gbnf(&src)
}

struct SchemaCompiler<'a> {
    root_doc: &'a Json,
    rules: Vec<String>,
    counter: usize,
    active_refs: HashSet<String>,
}

fn escape_gbnf_literal(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 2);
    out.push('"');
    for ch in raw.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\x{:02x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn json_const_gbnf(v: &Json) -> Result<String> {
    match v {
        Json::Null => Ok("\"null\"".into()),
        Json::Bool(true) => Ok("\"true\"".into()),
        Json::Bool(false) => Ok("\"false\"".into()),
        Json::Number(n) => {
            if n.as_f64().is_none() {
                return Err(Error::InvalidArgument(
                    "JSON Schema: non-finite number in const/enum".into(),
                ));
            }
            Ok(escape_gbnf_literal(n.as_str()))
        }
        Json::String(s) => {
            let quoted_json = crate::serve::chat::json_quote(s);
            Ok(escape_gbnf_literal(&quoted_json))
        }
        Json::Array(_) | Json::Object(_) => Err(Error::Unsupported(
            "JSON Schema: non-scalar object/array values inside enum/const are not supported"
                .into(),
        )),
    }
}

impl<'a> SchemaCompiler<'a> {
    fn next_rule_name(&mut self, prefix: &str) -> String {
        self.counter += 1;
        format!("s-{prefix}-{}", self.counter)
    }

    fn add_rule(&mut self, name: &str, rhs: &str) {
        self.rules.push(format!("{name} ::= {rhs}"));
    }

    fn resolve_ref(&self, r: &str) -> Result<&'a Json> {
        let Some(rest) = r.strip_prefix("#/") else {
            return Err(Error::Unsupported(format!(
                "JSON Schema: external or non-root $ref {r:?} is not supported"
            )));
        };
        let mut cur = self.root_doc;
        for seg in rest.split('/') {
            let unescaped = seg.replace("~1", "/").replace("~0", "~");
            cur = cur.get(&unescaped).ok_or_else(|| {
                Error::InvalidArgument(format!("JSON Schema: unresolved $ref {r:?}"))
            })?;
        }
        Ok(cur)
    }

    fn compile_schema(&mut self, schema: &'a Json, depth: usize) -> Result<String> {
        if depth > 32 {
            return Err(Error::Unsupported(
                "JSON Schema: nesting depth exceeds limit (32)".into(),
            ));
        }
        match schema {
            Json::Bool(true) => return Ok("json-any".into()),
            Json::Bool(false) => {
                return Err(Error::InvalidArgument(
                    "JSON Schema: unsatisfiable `false` schema".into(),
                ));
            }
            Json::Object(_) => {}
            _ => {
                return Err(Error::InvalidArgument(
                    "JSON Schema: schema node must be an object or boolean".into(),
                ));
            }
        }

        for &kw in UNSUPPORTED_KEYWORDS {
            if schema.get(kw).is_some_and(|v| !v.is_null()) {
                return Err(Error::Unsupported(format!(
                    "JSON Schema keyword {kw:?} is not supported (fail-closed contract)"
                )));
            }
        }

        if let Some(r_val) = schema.get("$ref") {
            let r_str = r_val
                .as_str()
                .ok_or_else(|| Error::InvalidArgument("JSON Schema: \"$ref\" must be a string".into()))?;
            if !self.active_refs.insert(r_str.to_string()) {
                return Err(Error::Unsupported(format!(
                    "JSON Schema: cyclic $ref {r_str:?} is not supported"
                )));
            }
            let target = self.resolve_ref(r_str)?;
            let res = self.compile_schema(target, depth + 1);
            self.active_refs.remove(r_str);
            return res;
        }

        if let Some(c) = schema.get("const") {
            super::bounds::reject_bounds(schema, "\"const\"")?;
            let lit = json_const_gbnf(c)?;
            let name = self.next_rule_name("const");
            self.add_rule(&name, &lit);
            return Ok(name);
        }

        if let Some(en) = schema.get("enum") {
            super::bounds::reject_bounds(schema, "\"enum\"")?;
            let arr = en
                .as_array()
                .ok_or_else(|| Error::InvalidArgument("JSON Schema: \"enum\" must be an array".into()))?;
            if arr.is_empty() {
                return Err(Error::InvalidArgument(
                    "JSON Schema: \"enum\" array must not be empty".into(),
                ));
            }
            let mut lits = Vec::with_capacity(arr.len());
            for item in arr {
                lits.push(json_const_gbnf(item)?);
            }
            let name = self.next_rule_name("enum");
            self.add_rule(&name, &lits.join(" | "));
            return Ok(name);
        }

        for comb in ["anyOf", "oneOf"] {
            if let Some(branches) = schema.get(comb) {
                super::bounds::reject_bounds(schema, comb)?;
                let arr = branches.as_array().ok_or_else(|| {
                    Error::InvalidArgument(format!("JSON Schema: {comb:?} must be an array"))
                })?;
                if arr.is_empty() || arr.len() > 16 {
                    return Err(Error::Unsupported(format!(
                        "JSON Schema: {comb:?} requires 1..=16 branches, got {}",
                        arr.len()
                    )));
                }
                let mut alts = Vec::with_capacity(arr.len());
                for br in arr {
                    alts.push(self.compile_schema(br, depth + 1)?);
                }
                let name = self.next_rule_name("union");
                self.add_rule(&name, &alts.join(" | "));
                return Ok(name);
            }
        }

        // Determine `"type"` (string, array of primitive type strings, or inferred from `properties` / `items`).
        if let Some(ty_val) = schema.get("type") {
            match ty_val {
                Json::String(t) => return self.compile_typed(schema, t.as_str(), depth),
                Json::Array(ts) => {
                    if ts.is_empty() {
                        return Err(Error::InvalidArgument(
                            "JSON Schema: \"type\" array must not be empty".into(),
                        ));
                    }
                    let mut alts = Vec::with_capacity(ts.len());
                    for tv in ts {
                        let t_str = tv.as_str().ok_or_else(|| {
                            Error::InvalidArgument("JSON Schema: \"type\" elements must be strings".into())
                        })?;
                        alts.push(self.compile_typed(schema, t_str, depth + 1)?);
                    }
                    let name = self.next_rule_name("tys");
                    self.add_rule(&name, &alts.join(" | "));
                    return Ok(name);
                }
                _ => {
                    return Err(Error::InvalidArgument(
                        "JSON Schema: \"type\" must be a string or array of strings".into(),
                    ));
                }
            }
        }

        if schema.get("properties").is_some() || schema.get("additionalProperties").is_some() {
            return self.compile_object(schema, depth);
        }
        if schema.get("items").is_some() || schema.get("prefixItems").is_some() {
            return self.compile_array(schema, depth);
        }
        super::bounds::reject_bounds(schema, "untyped schema")?;
        Ok("json-any".into())
    }

    fn compile_typed(&mut self, schema: &'a Json, ty: &str, depth: usize) -> Result<String> {
        match ty {
            "string" => super::bounds::compile_bounded_string(&mut self.rules, &mut self.counter, schema),
            "number" => super::bounds::compile_bounded_number(&mut self.rules, &mut self.counter, schema),
            "integer" => super::bounds::compile_bounded_integer(&mut self.rules, &mut self.counter, schema),
            "boolean" => Ok("json-bool".into()),
            "null" => Ok("json-null".into()),
            "object" => self.compile_object(schema, depth),
            "array" => self.compile_array(schema, depth),
            other => Err(Error::InvalidArgument(format!(
                "JSON Schema: unknown type {other:?}"
            ))),
        }
    }

    fn compile_array(&mut self, schema: &'a Json, depth: usize) -> Result<String> {
        let min_items = match schema.get("minItems").filter(|v| !v.is_null()) {
            None => 0usize,
            Some(v) => usize::try_from(v.as_u64().ok_or_else(|| {
                Error::InvalidArgument("JSON Schema: \"minItems\" must be a non-negative integer".into())
            })?)
            .unwrap_or(usize::MAX),
        };
        let max_items = match schema.get("maxItems").filter(|v| !v.is_null()) {
            None => None,
            Some(v) => Some(
                usize::try_from(v.as_u64().ok_or_else(|| {
                    Error::InvalidArgument(
                        "JSON Schema: \"maxItems\" must be a non-negative integer".into(),
                    )
                })?)
                .unwrap_or(usize::MAX),
            ),
        };
        if min_items > 32 || max_items.is_some_and(|mx| mx > 32 || mx < min_items) {
            return Err(Error::Unsupported(
                "JSON Schema: minItems/maxItems must satisfy 0 <= minItems <= maxItems <= 32".into(),
            ));
        }

        if let Some(pfx) = schema.get("prefixItems") {
            let arr = pfx.as_array().ok_or_else(|| {
                Error::InvalidArgument("JSON Schema: \"prefixItems\" must be an array".into())
            })?;
            if schema.get("items").and_then(Json::as_bool) != Some(false) {
                return Err(Error::Unsupported(
                    "JSON Schema: `prefixItems` requires `\"items\": false` (open-ended tuple tails are not supported)"
                        .into(),
                ));
            }
            if min_items > arr.len() || max_items.is_some_and(|mx| mx != arr.len()) {
                return Err(Error::Unsupported(
                    "JSON Schema: `prefixItems` with `items: false` requires `minItems <= len` and `maxItems == len` (if set)"
                        .into(),
                ));
            }
            if arr.is_empty() {
                let name = self.next_rule_name("tuple");
                self.add_rule(&name, "\"[\" ws \"]\"");
                return Ok(name);
            }
            let mut elem_rules = Vec::with_capacity(arr.len());
            for item_s in arr {
                elem_rules.push(self.compile_schema(item_s, depth + 1)?);
            }
            let mut seq = String::from("\"[\" ws ");
            for (i, er) in elem_rules.iter().enumerate() {
                if i > 0 {
                    seq.push_str(" ws \",\" ws ");
                }
                seq.push_str(er);
            }
            seq.push_str(" ws \"]\"");
            let name = self.next_rule_name("tuple");
            self.add_rule(&name, &seq);
            return Ok(name);
        }

        let item_rule = match schema.get("items") {
            None => "json-any".into(),
            Some(Json::Array(_)) => {
                return Err(Error::Unsupported(
                    "JSON Schema: draft-07 array-valued `items` tuple syntax is not supported; use `prefixItems`"
                        .into(),
                ));
            }
            Some(s) => self.compile_schema(s, depth + 1)?,
        };

        let rhs = match (min_items, max_items) {
            (0, None) => format!("\"[\" ws ({item_rule} (ws \",\" ws {item_rule})* ws)? \"]\""),
            (0, Some(0)) => "\"[\" ws \"]\"".into(),
            (0, Some(mx)) => {
                let rem = mx - 1;
                format!("\"[\" ws ({item_rule} (ws \",\" ws {item_rule}){{0,{rem}}} ws)? \"]\"")
            }
            (mn, None) => {
                let rem = mn - 1;
                if rem == 0 {
                    format!("\"[\" ws {item_rule} (ws \",\" ws {item_rule})* ws \"]\"")
                } else {
                    format!(
                        "\"[\" ws {item_rule} (ws \",\" ws {item_rule}){{{rem}}} (ws \",\" ws {item_rule})* ws \"]\""
                    )
                }
            }
            (mn, Some(mx)) => {
                let min_tail = mn - 1;
                let max_tail = mx - 1;
                format!(
                    "\"[\" ws {item_rule} (ws \",\" ws {item_rule}){{{min_tail},{max_tail}}} ws \"]\""
                )
            }
        };
        let name = self.next_rule_name("arr");
        self.add_rule(&name, &rhs);
        Ok(name)
    }

    fn compile_object(&mut self, schema: &'a Json, depth: usize) -> Result<String> {
        let mut req_set = HashSet::new();
        if let Some(req_val) = schema.get("required") {
            let arr = req_val.as_array().ok_or_else(|| {
                Error::InvalidArgument("JSON Schema: \"required\" must be an array of strings".into())
            })?;
            for item in arr {
                let s = item.as_str().ok_or_else(|| {
                    Error::InvalidArgument("JSON Schema: \"required\" items must be strings".into())
                })?;
                req_set.insert(s.to_string());
            }
        }

        let props_entries = match schema.get("properties") {
            None => None,
            Some(Json::Object(entries)) => Some(entries.as_slice()),
            Some(_) => {
                return Err(Error::InvalidArgument(
                    "JSON Schema: \"properties\" must be an object".into(),
                ));
            }
        };

        let addl = schema.get("additionalProperties");
        let addl_rule: Option<String> = match addl {
            None => {
                if props_entries.is_none() && req_set.is_empty() {
                    return Ok("json-object".into());
                }
                None
            }
            Some(Json::Bool(false)) => None,
            Some(Json::Bool(true)) => Some("json-any".into()),
            Some(s) => Some(self.compile_schema(s, depth + 1)?),
        };

        let entries = props_entries.unwrap_or(&[]);
        for r_key in &req_set {
            if !entries.iter().any(|(k, _)| k == r_key) {
                return Err(Error::InvalidArgument(format!(
                    "JSON Schema: required property {r_key:?} is missing from \"properties\""
                )));
            }
        }

        if entries.is_empty() {
            return match addl_rule {
                None => {
                    let name = self.next_rule_name("empty-obj");
                    self.add_rule(&name, "\"{\" ws \"}\"");
                    Ok(name)
                }
                Some(val_r) => {
                    let kv = self.next_rule_name("kv");
                    self.add_rule(&kv, &format!("json-string ws \":\" ws {val_r}"));
                    let obj = self.next_rule_name("map");
                    self.add_rule(
                        &obj,
                        &format!("\"{{\" ws ({kv} (ws \",\" ws {kv})* ws)? \"}}\""),
                    );
                    Ok(obj)
                }
            };
        }

        // Compile each declared property into its `"key" ws ":" ws <value_rule>` nonterminal in
        // deterministic schema declaration order (matching GGUF reference JSON-Schema->GBNF ordering,
        // maximizing Rank 8 forced-token batched fast-forward across fixed JSON object keys!).
        let mut prop_specs: Vec<(String, bool)> = Vec::with_capacity(entries.len());
        for (k, prop_schema) in entries {
            let val_rule = self.compile_schema(prop_schema, depth + 1)?;
            let kv_rule = self.next_rule_name("prop");
            let key_lit = escape_gbnf_literal(&crate::serve::chat::json_quote(k));
            self.add_rule(&kv_rule, &format!("{key_lit} ws \":\" ws {val_rule}"));
            prop_specs.push((kv_rule, req_set.contains(k)));
        }

        let extra_tail_kv = addl_rule.map(|val_r| {
            let kv = self.next_rule_name("addl-kv");
            self.add_rule(&kv, &format!("json-string ws \":\" ws {val_r}"));
            kv
        });

        // Build right-recursive suffix rules `tail_i` representing valid member lists starting at `i`
        // when at least one member from `i..` is emitted:
        // - If `prop[i]` is required: `prop[i]` followed by optional `, tail_next`.
        // - If `prop[i]` is optional: `(prop[i] (, tail_next)?) | tail_next`.
        let mut suffix_nonempty: Option<String> = extra_tail_kv.map(|kv| {
            let r = self.next_rule_name("extra-list");
            self.add_rule(&r, &format!("{kv} (ws \",\" ws {kv})*"));
            r
        });
        let mut suffix_can_be_empty = true;

        for (kv_rule, is_req) in prop_specs.into_iter().rev() {
            let next_rule_opt = suffix_nonempty.take();
            let cur_name = self.next_rule_name("members");
            match (is_req, next_rule_opt, suffix_can_be_empty) {
                (true, None, _) => {
                    self.add_rule(&cur_name, &kv_rule);
                    suffix_can_be_empty = false;
                }
                (true, Some(nxt), true) => {
                    self.add_rule(&cur_name, &format!("{kv_rule} (ws \",\" ws {nxt})?"));
                    suffix_can_be_empty = false;
                }
                (true, Some(nxt), false) => {
                    self.add_rule(&cur_name, &format!("{kv_rule} ws \",\" ws {nxt}"));
                    suffix_can_be_empty = false;
                }
                (false, None, _) => {
                    self.add_rule(&cur_name, &kv_rule);
                }
                (false, Some(nxt), true) => {
                    self.add_rule(
                        &cur_name,
                        &format!("{kv_rule} (ws \",\" ws {nxt})? | {nxt}"),
                    );
                }
                (false, Some(nxt), false) => {
                    self.add_rule(&cur_name, &format!("({kv_rule} ws \",\" ws)? {nxt}"));
                }
            }
            suffix_nonempty = Some(cur_name);
        }

        let obj_name = self.next_rule_name("obj");
        match (suffix_nonempty, suffix_can_be_empty) {
            (None, _) => self.add_rule(&obj_name, "\"{\" ws \"}\""),
            (Some(body), true) => {
                self.add_rule(&obj_name, &format!("\"{{\" ws ({body} ws)? \"}}\""));
            }
            (Some(body), false) => {
                self.add_rule(&obj_name, &format!("\"{{\" ws {body} ws \"}}\""));
            }
        }
        Ok(obj_name)
    }
}

/// Compile a JSON Schema document into a fail-closed [`Grammar`].
pub fn compile_json_schema(schema: &Json) -> Result<Grammar> {
    let mut sc = SchemaCompiler {
        root_doc: schema,
        rules: Vec::new(),
        counter: 0,
        active_refs: HashSet::new(),
    };
    let root_sub = sc.compile_schema(schema, 0)?;
    let mut gbnf = format!("root ::= ws {root_sub} [ \\n]?\n");
    for r in &sc.rules {
        gbnf.push_str(r);
        gbnf.push('\n');
    }
    gbnf.push_str(BASE_JSON_GBNF);
    compile_gbnf(&gbnf)
}
