//! Abstract syntax tree for Jinja2 chat templates.

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    FloorDiv,
    Mod,
    Pow,
    Concat,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    In,
    NotIn,
    And,
    Or,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum UnaryOp {
    Neg,
    Pos,
    Not,
}

#[derive(Clone, Debug, Default)]
pub struct CallArgs {
    pub pos: Vec<Expr>,
    pub kwargs: Vec<(String, Expr)>,
}

#[derive(Clone, Debug)]
pub enum Expr {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Ident(String),
    List(Vec<Expr>),
    Tuple(Vec<Expr>),
    Map(Vec<(Expr, Expr)>),
    Unary(UnaryOp, Box<Expr>),
    Binary(BinOp, Box<Expr>, Box<Expr>),
    Ternary {
        cond: Box<Expr>,
        then_expr: Box<Expr>,
        else_expr: Option<Box<Expr>>,
    },
    Attr(Box<Expr>, String),
    Index(Box<Expr>, Box<Expr>),
    Slice {
        target: Box<Expr>,
        start: Option<Box<Expr>>,
        stop: Option<Box<Expr>>,
        step: Option<Box<Expr>>,
    },
    Call(Box<Expr>, CallArgs),
    MethodCall {
        target: Box<Expr>,
        method: String,
        args: CallArgs,
    },
    Filter {
        expr: Box<Expr>,
        name: String,
        args: CallArgs,
    },
    Test {
        expr: Box<Expr>,
        negated: bool,
        name: String,
        args: CallArgs,
    },
}

#[derive(Clone, Debug)]
pub enum AssignTarget {
    Var(String),
    Tuple(Vec<String>),
    Attr { obj: String, field: String },
}

#[derive(Clone, Debug)]
pub struct MacroParam {
    pub name: String,
    pub default: Option<Expr>,
}

#[derive(Clone, Debug)]
pub struct MacroDef {
    pub name: String,
    pub params: Vec<MacroParam>,
    pub body: Vec<Stmt>,
}

#[derive(Clone, Debug)]
pub enum Stmt {
    Raw(String),
    Output(Expr),
    If {
        branches: Vec<(Expr, Vec<Stmt>)>,
        else_body: Vec<Stmt>,
    },
    For {
        target: AssignTarget,
        iter: Expr,
        filter: Option<Expr>,
        body: Vec<Stmt>,
        else_body: Vec<Stmt>,
    },
    Set {
        target: AssignTarget,
        value: Expr,
    },
    SetBlock {
        name: String,
        filters: Vec<(String, CallArgs)>,
        body: Vec<Stmt>,
    },
    Macro(MacroDef),
    Generation(Vec<Stmt>),
    Do(Expr),
    Break,
    Continue,
}
