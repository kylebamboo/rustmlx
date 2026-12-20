//! Starting a tool-call grammar over after each message (Muse, Inkling: one call per message).

use super::{GrammarActivation, GrammarSession};

impl GrammarSession {
    /// A tool-call message ended. A grammar made with [`super::Grammar::with_restart`] matches
    /// one call per message: a lazy one goes back to its start and waits for the next call-open
    /// trigger, so the next message can hold another call. A forced one is released instead: it
    /// forced the first call, and a later call is the model's choice, as with the reference's
    /// `required` grammar, which admits more calls but does not ask for them. `true` when it
    /// restarted or was released; `false` for other grammars and for one that was never armed.
    ///
    /// Speculative drafting ([`super::GrammarDraftProbe`]) works on a copy of the current state
    /// and never sees a message end, so a grammar that restarts has no draft past the end of its
    /// call.
    pub fn restart_after_message(&mut self) -> bool {
        let Some(start) = self.start.clone().filter(|_| self.active) else {
            return false;
        };
        self.released = matches!(self.activation, GrammarActivation::OnAnswerStart);
        self.pda = start;
        self.active = false;
        self.gate_open = false;
        self.allow_strip_newlines = false;
        self.preamble_ids.clear();
        true
    }
}
