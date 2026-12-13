//! When the frame pool's cached memory goes back to the driver: once, after the engine has had
//! no photo in flight for [`POOL_IDLE_TRIM`].

use std::time::{Duration, Instant};

/// Idle time after which the frame pool is trimmed.
pub(super) const POOL_IDLE_TRIM: Duration = Duration::from_secs(30);

/// The idle clock, ticked by the health check.
#[derive(Default)]
pub(super) struct IdleTrim {
    idle_since: Option<Instant>,
    trimmed: bool,
}

impl IdleTrim {
    /// Whether the pool is to be trimmed at `now`: true once per idle period, when no photo has
    /// been in flight (`busy` false) for `after`; any busy tick restarts the clock.
    pub(super) fn due(&mut self, now: Instant, busy: bool, after: Duration) -> bool {
        if busy {
            self.idle_since = None;
            self.trimmed = false;
            return false;
        }
        let since = *self.idle_since.get_or_insert(now);
        if self.trimmed || now.duration_since(since) < after {
            return false;
        }
        self.trimmed = true;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const AFTER: Duration = Duration::from_secs(30);

    #[test]
    fn trims_once_after_the_idle_time_and_never_while_busy() {
        let t0 = Instant::now();
        let at = |s: u64| t0 + Duration::from_secs(s);
        let mut idle = IdleTrim::default();
        assert!(!idle.due(at(0), true, AFTER), "busy: no clock");
        assert!(!idle.due(at(10), false, AFTER), "idle clock starts");
        assert!(!idle.due(at(39), false, AFTER), "29 s idle is not enough");
        assert!(idle.due(at(40), false, AFTER), "30 s idle trims");
        assert!(!idle.due(at(80), false, AFTER), "once per idle period");
        assert!(!idle.due(at(90), true, AFTER), "work resumes");
        assert!(!idle.due(at(100), false, AFTER), "the clock restarted");
        assert!(!idle.due(at(129), false, AFTER));
        assert!(
            idle.due(at(130), false, AFTER),
            "trims again after the next idle period"
        );
    }

    #[test]
    fn a_busy_tick_inside_the_idle_time_resets_the_clock() {
        let t0 = Instant::now();
        let at = |s: u64| t0 + Duration::from_secs(s);
        let mut idle = IdleTrim::default();
        assert!(!idle.due(at(0), false, AFTER));
        assert!(!idle.due(at(20), true, AFTER));
        assert!(
            !idle.due(at(40), false, AFTER),
            "only 0 s idle since the busy tick"
        );
    }
}
