//! The mapped pictures a sink still reads: [`Held`] keeps at most `limit` of them, in the order
//! they were shown, and gives each back only after the sink's completion says its reads are over.
//!
//! A picture's output surface is owned by the sink from the map until the unmap. A sink that queued
//! its reads on the card and returned (no host wait) hands back a [`ReadsDone`]; unmapping before
//! it completes would let NVDEC write the next picture over a surface a kernel still reads (the
//! "picture of two maps earlier" failure of the stale-frame fix). The completion is a CUDA event
//! the sink recorded after its last read (CUDA Programming Guide 13, "Streams" and "Events":
//! `cuEventQuery` asks without waiting, `cuEventSynchronize` waits).

use std::collections::VecDeque;

use crate::error::VideoError;

/// A sink's reads of a mapped picture, queued on the card.
pub trait ReadsDone: Send + std::fmt::Debug {
    /// Whether every read is over, asked without waiting (`cuEventQuery`).
    ///
    /// # Errors
    ///
    /// [`VideoError`] when the card reports a fault other than "not ready".
    fn is_done(&self) -> Result<bool, VideoError>;

    /// Blocks until every read is over (`cuEventSynchronize`).
    ///
    /// # Errors
    ///
    /// [`VideoError`] when the wait fails.
    fn wait(&self) -> Result<(), VideoError>;
}

struct Entry<T> {
    reads: Box<dyn ReadsDone>,
    picture: T,
}

/// Up to `limit` pictures `T` whose sink's reads may still be running.
pub struct Held<T> {
    limit: usize,
    queue: VecDeque<Entry<T>>,
}

impl<T> Held<T> {
    /// An empty queue for at most `limit` pictures (at least one).
    #[must_use]
    pub fn new(limit: usize) -> Self {
        let limit = limit.max(1);
        Self {
            limit,
            queue: VecDeque::with_capacity(limit),
        }
    }

    /// Pictures held now.
    #[must_use]
    pub fn len(&self) -> usize {
        self.queue.len()
    }

    /// Whether nothing is held.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }

    /// Frees the room for one more picture: the oldest pictures whose reads are over are given
    /// back to `unmap` without waiting; when the queue is still full, the oldest is waited for.
    ///
    /// # Errors
    ///
    /// The completion's error. The picture it guarded is unmapped all the same: the caller cannot
    /// use the decoder after a card fault, and a leaked surface helps nobody.
    pub fn make_room(&mut self, mut unmap: impl FnMut(T)) -> Result<(), VideoError> {
        while let Some(front) = self.queue.front() {
            if front.reads.is_done()? {
                self.retire_front(&mut unmap, false)?;
            } else {
                break;
            }
        }
        while self.queue.len() >= self.limit {
            self.retire_front(&mut unmap, true)?;
        }
        Ok(())
    }

    /// Holds `picture` until `reads` is over. [`Self::make_room`] ran before the picture was
    /// mapped, so the queue holds fewer than `limit` (the decoder refuses a map past its output
    /// surfaces).
    pub fn push(&mut self, picture: T, reads: Box<dyn ReadsDone>) {
        self.queue.push_back(Entry { reads, picture });
    }

    /// Waits for every held picture's reads and gives each back, oldest first: before the decoder
    /// is rebuilt, at the end of the stream and before it is destroyed.
    ///
    /// # Errors
    ///
    /// The first completion error; every picture is unmapped all the same.
    pub fn drain(&mut self, mut unmap: impl FnMut(T)) -> Result<(), VideoError> {
        let mut first = Ok(());
        while !self.queue.is_empty() {
            let retired = self.retire_front(&mut unmap, true);
            if first.is_ok() {
                first = retired;
            }
        }
        first
    }

    /// Gives back the oldest picture, after a wait for its reads unless they are known to be over.
    fn retire_front(&mut self, unmap: &mut impl FnMut(T), wait: bool) -> Result<(), VideoError> {
        let Some(front) = self.queue.pop_front() else {
            return Ok(());
        };
        let waited = if wait { front.reads.wait() } else { Ok(()) };
        unmap(front.picture);
        waited
    }
}

impl<T> Drop for Held<T> {
    /// A queue dropped with pictures in it (the decoder is going away, which unmaps them) still
    /// waits for the reads: the decoder's memory must not go while a kernel reads it.
    fn drop(&mut self) {
        for entry in self.queue.drain(..) {
            let _ = entry.reads.wait();
        }
    }
}

#[cfg(test)]
mod tests;
