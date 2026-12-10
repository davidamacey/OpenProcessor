//! The log of the server: JSON lines on stderr, each with the member of the combined container that
//! wrote it.
//!
//! In the home layout the front, uvicorn, two Celery workers and the beat share one container and so one
//! log stream. Every member's s6 run script sets `OP_LOG_SOURCE`, and the line carries it as the
//! field `log_source` (the Python side adds the same field, `src/core/logging.py`), which the log
//! collector turns into a label. Without the variable no field is added.
//!
//! `tracing-subscriber` has no static field for the JSON format, and its documented extension point is
//! [`FormatEvent`]: this one formats the event with the stock JSON formatter and puts the field first.
//! `tests/process.rs` runs the binary and reads the field off its log lines.

use std::fmt;

use op_config::{Env, EnvError};
use tracing::{Event, Subscriber};
use tracing_subscriber::fmt::FmtContext;
use tracing_subscriber::fmt::format::{
    Format, FormatEvent, FormatFields, Json, JsonFields, Writer,
};
use tracing_subscriber::registry::LookupSpan;

/// The setting that names the member.
pub const LOG_SOURCE: &str = "OP_LOG_SOURCE";

/// The stock JSON event format with the member's name added to every line.
struct Sourced {
    inner: Format<Json>,
    /// `{"log_source":"<name>",` or nothing.
    prefix: Option<String>,
}

impl<S, N> FormatEvent<S, N> for Sourced
where
    S: Subscriber + for<'a> LookupSpan<'a>,
    N: for<'a> FormatFields<'a> + 'static,
{
    fn format_event(
        &self,
        ctx: &FmtContext<'_, S, N>,
        mut writer: Writer<'_>,
        event: &Event<'_>,
    ) -> fmt::Result {
        let Some(prefix) = &self.prefix else {
            return self.inner.format_event(ctx, writer, event);
        };
        let mut line = String::new();
        self.inner
            .format_event(ctx, Writer::new(&mut line), event)?;
        match line.strip_prefix('{') {
            Some(rest) => {
                writer.write_str(prefix)?;
                writer.write_str(rest)
            }
            // not an object: leave what the formatter wrote
            None => writer.write_str(&line),
        }
    }
}

/// The event format: JSON, flattened, with the current span, and the member's name when `source` is set.
fn event_format(source: &str) -> Sourced {
    let prefix = (!source.is_empty()).then(|| {
        let name = serde_json::to_string(source).unwrap_or_else(|_| String::from("\"\""));
        format!("{{\"log_source\":{name},")
    });
    Sourced {
        inner: tracing_subscriber::fmt::format()
            .json()
            .flatten_event(true)
            .with_current_span(true)
            .with_span_list(false),
        prefix,
    }
}

/// Install the server's log on stderr.
///
/// # Errors
///
/// [`EnvError`] when `OP_LOG_SOURCE` is not valid Unicode.
pub fn init(env: &Env) -> Result<(), EnvError> {
    let source: String = env.get(LOG_SOURCE, String::new())?;
    tracing_subscriber::fmt()
        .fmt_fields(JsonFields::new())
        .event_format(event_format(source.trim()))
        .with_max_level(tracing::Level::INFO)
        .with_writer(std::io::stderr)
        .init();
    Ok(())
}
