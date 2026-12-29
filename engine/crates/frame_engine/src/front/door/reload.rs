//! The clients file read again without a restart: a restart loads every model again, which takes
//! minutes.
//!
//! Two things ask for it. SIGHUP, for whoever has just written the file. And a look every
//! [`EVERY`], because nobody can send a signal where the file comes from a mounted secret: an
//! orchestrator swaps the link under a running container. The look reads the files whole (they are
//! small) instead of comparing times, so a secret that changed behind an unchanged clients file is seen
//! too.

use std::io;
use std::time::Duration;

use tokio::signal::unix::{Signal, SignalKind, signal};
use tokio::time::{MissedTickBehavior, interval};

use super::{Door, names, now};

/// How often the files are looked at. A caller whose secret was rotated is refused for at most this
/// long; the container's health check fails only at its third miss, 30 s.
pub const EVERY: Duration = Duration::from_secs(5);

/// The SIGHUP handler. The default action of SIGHUP ends the process, so [`Hangup::catch`] is the first
/// thing the serving command does, before a model load of minutes. The stream exists from then on, so
/// a signal that comes before [`Hangup::watch`] is kept, and read there first.
#[derive(Debug)]
pub struct Hangup(Signal);

impl Hangup {
    /// Installs the handler.
    ///
    /// # Errors
    ///
    /// The handler cannot be installed.
    pub fn catch() -> io::Result<Self> {
        signal(SignalKind::hangup()).map(Self)
    }

    /// Keeps `door`'s clients as its file has them, for as long as the runtime runs: read at a signal
    /// and every `every`. A file that cannot be used changes nothing and is logged with the reason,
    /// once for each reason and at every signal.
    pub fn watch(mut self, door: Door, every: Duration) {
        tokio::spawn(async move {
            let mut look = interval(every);
            look.set_missed_tick_behavior(MissedTickBehavior::Delay);
            let mut fault = String::new();
            loop {
                let asked = tokio::select! {
                    Some(()) = self.0.recv() => true,
                    _ = look.tick() => false,
                };
                let reading = door.clone();
                let read = tokio::task::spawn_blocking(move || reading.read_again()).await;
                let why = match read {
                    Ok(Ok(changed)) => {
                        if changed || asked {
                            tracing::info!(
                                "the clients file was read again ({}): {}",
                                if changed { "changed" } else { "nothing new" },
                                names(&now(&door.table))
                            );
                        }
                        String::new()
                    }
                    Ok(Err(e)) => e.to_string(),
                    Err(e) => e.to_string(),
                };
                if !why.is_empty() && (asked || why != fault) {
                    tracing::error!("the clients stay as they were: {why}");
                }
                fault = why;
            }
        });
    }
}
