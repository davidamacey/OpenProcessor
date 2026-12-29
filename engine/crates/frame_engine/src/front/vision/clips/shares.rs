//! What the callers of the clips take of something there is little of: each no more than half of it, so
//! that the clips of one app leave room for those of another.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use tokio::sync::Notify;

/// Why a caller gets no share.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum NoShare {
    /// Too little is left of all of it.
    All,
    /// The caller has its part.
    Own,
}

/// The whole of it, and who holds what.
#[derive(Debug)]
pub(super) struct Shares {
    most: u64,
    held: Arc<Held>,
}

#[derive(Debug, Default)]
struct Held {
    by: Mutex<BTreeMap<String, u64>>,
    changed: Notify,
}

impl Held {
    fn by(&self) -> MutexGuard<'_, BTreeMap<String, u64>> {
        self.by.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// What one caller holds, given back when it is dropped.
#[derive(Debug)]
pub(super) struct Share {
    held: Arc<Held>,
    client: String,
    amount: u64,
}

impl Drop for Share {
    fn drop(&mut self) {
        let mut by = self.held.by();
        if let Some(theirs) = by.get_mut(&self.client) {
            *theirs -= self.amount;
            if *theirs == 0 {
                by.remove(&self.client);
            }
        }
        drop(by);
        self.held.changed.notify_waiters();
    }
}

impl Shares {
    /// Shares of `most`.
    pub(super) fn new(most: u64) -> Self {
        Self {
            most,
            held: Arc::default(),
        }
    }

    /// `amount` of it for `client`.
    ///
    /// # Errors
    ///
    /// Why there is none.
    pub(super) fn take(&self, client: &str, amount: u64) -> Result<Share, NoShare> {
        let mut by = self.held.by();
        let total: u64 = by.values().sum();
        if amount > self.most - total {
            return Err(NoShare::All);
        }
        let theirs = by.get(client).copied().unwrap_or(0) + amount;
        if theirs > self.most.div_ceil(2) {
            return Err(NoShare::Own);
        }
        by.insert(client.to_owned(), theirs);
        drop(by);
        Ok(Share {
            held: Arc::clone(&self.held),
            client: client.to_owned(),
            amount,
        })
    }

    /// All that is held.
    #[cfg(test)]
    pub(super) fn held(&self) -> u64 {
        self.held.by().values().sum()
    }

    /// Completes when nobody holds any of it.
    pub(super) async fn returned(&self) {
        loop {
            let mut changed = std::pin::pin!(self.held.changed.notified());
            // before the look: a share given back after it is not missed
            changed.as_mut().enable();
            if self.held.by().is_empty() {
                return;
            }
            changed.await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_caller_leaves_half_to_the_others() {
        let shares = Shares::new(5);
        let ours = shares.take("a", 2).expect("free");
        let more = shares.take("a", 1).expect("three of five");
        assert_eq!(shares.take("a", 1).err(), Some(NoShare::Own));
        let theirs = shares.take("b", 2).expect("the rest");
        assert_eq!(shares.take("b", 1).err(), Some(NoShare::All));
        assert_eq!(shares.take("c", u64::MAX).err(), Some(NoShare::All));
        drop(more);
        assert!(shares.take("a", 1).is_ok());
        drop((ours, theirs));
        assert_eq!(shares.held(), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn who_waits_for_the_last_share_is_told() {
        let shares = Shares::new(2);
        shares.returned().await;
        let share = shares.take("a", 1).expect("free");
        let wait = tokio::time::timeout(std::time::Duration::from_secs(1), shares.returned());
        assert!(wait.await.is_err(), "it is still held");
        let give = async {
            tokio::task::yield_now().await;
            drop(share);
        };
        let wait = tokio::time::timeout(std::time::Duration::from_secs(1), shares.returned());
        assert!(tokio::join!(wait, give).0.is_ok());
    }
}
