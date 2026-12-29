//! The outcome per check, as JSON and as a table.

use std::fmt::Write as _;

use serde::Serialize;

/// How one check ended.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "status", content = "why", rename_all = "snake_case")]
pub enum Outcome {
    /// Everything it looks at held.
    Passed,
    /// The first thing that did not.
    Failed(String),
    /// The engine does not serve what it looks at, or the kit has no input for it. Neither a pass
    /// nor a failure.
    NotServed,
}

/// One check.
#[derive(Debug, Clone, Serialize)]
pub struct CheckResult {
    /// Its id, for example `G1`.
    pub id: &'static str,
    /// What it looks at.
    pub applies_to: &'static str,
    /// How it ended.
    pub outcome: Outcome,
    /// What limits the answer: why nothing was looked at.
    pub note: Option<String>,
}

/// The outcomes of one run.
#[derive(Debug, Clone, Serialize)]
pub struct Report {
    /// One per check run, in the order they ran.
    pub results: Vec<CheckResult>,
}

impl Report {
    fn ids(&self, wanted: impl Fn(&Outcome) -> bool) -> Vec<&'static str> {
        self.results
            .iter()
            .filter(|result| wanted(&result.outcome))
            .map(|result| result.id)
            .collect()
    }

    /// The ids of the checks that failed.
    pub fn failed(&self) -> Vec<&'static str> {
        self.ids(|outcome| matches!(outcome, Outcome::Failed(_)))
    }

    /// The ids of the checks that looked at nothing.
    pub fn not_served(&self) -> Vec<&'static str> {
        self.ids(|outcome| *outcome == Outcome::NotServed)
    }

    /// One line per check and the counts.
    pub fn table(&self) -> String {
        let mut table = String::new();
        for result in &self.results {
            let (word, why) = match &result.outcome {
                Outcome::Passed => ("passed", ""),
                Outcome::Failed(why) => ("FAILED", why.as_str()),
                Outcome::NotServed => ("not served", ""),
            };
            let note = result.note.as_deref().unwrap_or_default();
            // Writing to a String cannot fail.
            let _ = writeln!(
                table,
                "{:<4}{word:<12}{} {why}{note}",
                result.id, result.applies_to
            );
        }
        let failed = self.failed().len();
        let skipped = self.not_served().len();
        let passed = self.results.len() - failed - skipped;
        let _ = writeln!(
            table,
            "{passed} passed, {failed} failed, {skipped} not served"
        );
        table
    }
}
