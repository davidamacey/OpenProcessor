//! What a loaded detector offers its callers: the lowest score a compact read of its output may
//! drop (`decode_score_floor` of its manifest, plan 06 K3).
//!
//! One table belongs to one engine: [`NativeFamilies`](super::families::NativeFamilies) fills it as
//! it loads a detector and [`InProcess`](super::InProcess) answers callers from it, so two engines
//! in one process never see each other's floors. An entry lives as long as the session that made
//! it: dropping the session ([`FloorGuard`]) removes the entry unless a later load of the same name
//! has replaced it. A model with no entry is read in full.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

/// One engine's detector floors, by model name.
#[derive(Debug, Default)]
pub struct DetectorFloors {
    entries: Mutex<HashMap<String, (u64, f32)>>,
    next: Mutex<u64>,
}

impl DetectorFloors {
    /// The floor `model` offers, if it is loaded with one.
    #[must_use]
    pub fn get(&self, model: &str) -> Option<f32> {
        self.entries
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(model)
            .map(|(_, floor)| *floor)
    }

    /// Records that `model` is loaded and offers `floor` (`None`: it offers none, which also drops
    /// what an earlier load of the name offered). The entry goes when the returned guard drops.
    #[must_use]
    pub fn offer(self: &Arc<Self>, model: &str, floor: Option<f32>) -> FloorGuard {
        let token = {
            let mut next = self.next.lock().unwrap_or_else(PoisonError::into_inner);
            *next += 1;
            *next
        };
        let mut entries = self.entries.lock().unwrap_or_else(PoisonError::into_inner);
        match floor {
            Some(floor) => entries.insert(model.to_owned(), (token, floor)),
            None => entries.remove(model),
        };
        FloorGuard {
            table: Arc::clone(self),
            model: model.to_owned(),
            token,
        }
    }
}

/// Removes the entry [`DetectorFloors::offer`] made when the session that offered it is dropped.
#[derive(Debug)]
pub struct FloorGuard {
    table: Arc<DetectorFloors>,
    model: String,
    token: u64,
}

impl Drop for FloorGuard {
    fn drop(&mut self) {
        let mut entries = self
            .table
            .entries
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        // a later load of the name has its own token and keeps its entry
        if entries
            .get(&self.model)
            .is_some_and(|(t, _)| *t == self.token)
        {
            entries.remove(&self.model);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_loaded_detector_offers_its_floor_and_unloading_takes_it_back() {
        let table = Arc::new(DetectorFloors::default());
        assert_eq!(table.get("scrfd"), None);
        let guard = table.offer("scrfd", Some(0.3));
        assert_eq!(table.get("scrfd"), Some(0.3));
        drop(guard);
        assert_eq!(table.get("scrfd"), None);
    }

    #[test]
    fn a_reload_replaces_the_floor_and_the_old_session_dropping_leaves_the_new_one() {
        let table = Arc::new(DetectorFloors::default());
        let old = table.offer("scrfd", Some(0.3));
        let new = table.offer("scrfd", Some(0.4));
        assert_eq!(table.get("scrfd"), Some(0.4));
        drop(old);
        assert_eq!(table.get("scrfd"), Some(0.4), "the old session's drop");
        drop(new);
        assert_eq!(table.get("scrfd"), None);
    }

    #[test]
    fn a_reload_without_a_floor_drops_the_one_the_old_load_offered() {
        let table = Arc::new(DetectorFloors::default());
        let _old = table.offer("scrfd", Some(0.3));
        let _new = table.offer("scrfd", None);
        assert_eq!(table.get("scrfd"), None);
    }

    #[test]
    fn two_tables_do_not_see_each_other() {
        let (a, b) = (
            Arc::new(DetectorFloors::default()),
            Arc::new(DetectorFloors::default()),
        );
        let _guard = a.offer("scrfd", Some(0.3));
        assert_eq!(b.get("scrfd"), None);
    }
}
