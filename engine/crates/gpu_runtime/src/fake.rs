// Adapted from transcribe-app `engine/crates/ot-engine-gpu/src/fake.rs`, branch release/v0.8.0 at
// 748d2d78e (AGPL-3.0-or-later, same owner).
// Changes: the fake device counts its live device bytes and can refuse allocations (out of memory,
// then recovery) so the runtime's rules can be tested; the manual clock is `gpu_sched`'s.

//! Test doubles for the traits that reach a real card, for the tests of this crate and of the
//! crates that code against its traits. Nothing in a production path constructs them.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

use crate::card::{CudaCard, CudaIdentity, NvmlCard, PciAddress};
use crate::device::{CopySpan, CopyToken, DeviceBackend, Direction, check_fits};
use crate::nvml::{NvmlDeviceInfo, NvmlReading, NvmlSource};
use crate::{GpuError, MemoryProbe, ModelId, RuntimeEvents, VramProbe};

/// A [`VramProbe`] whose free memory the test sets.
#[derive(Debug)]
pub struct FakeProbe {
    free: AtomicU64,
    total: u64,
}

impl FakeProbe {
    /// A device of `total` bytes with `free` bytes free.
    pub fn new(free: u64, total: u64) -> Self {
        Self {
            free: AtomicU64::new(free),
            total,
        }
    }

    /// Change what the device reports free, as another process would.
    pub fn set_free(&self, free: u64) {
        self.free.store(free, Ordering::SeqCst);
    }
}

impl VramProbe for FakeProbe {
    fn mem_info(&self) -> Result<(u64, u64), GpuError> {
        Ok((self.free.load(Ordering::SeqCst), self.total))
    }
}

/// A [`CudaIdentity`] whose ordinals are the cards given, in that order: the CUDA numbering
/// the test sets up, `FASTEST_FIRST` or PCI order.
#[derive(Debug, Default)]
pub struct FakeCuda {
    cards: Vec<CudaCard>,
}

impl FakeCuda {
    /// Ordinal `i` is `cards[i]`.
    pub fn new(cards: Vec<CudaCard>) -> Self {
        Self { cards }
    }
}

impl CudaIdentity for FakeCuda {
    fn card(&self, ordinal: u32) -> Result<CudaCard, GpuError> {
        usize::try_from(ordinal)
            .ok()
            .and_then(|i| self.cards.get(i))
            .cloned()
            .ok_or_else(|| GpuError::NoDevice {
                ordinal,
                visible: u32::try_from(self.cards.len()).unwrap_or(u32::MAX),
            })
    }
}

/// An [`NvmlSource`] over a fixed list of cards, logging every UUID and PCI address it is
/// asked about.
#[derive(Debug, Default)]
pub struct FakeNvml {
    devices: Vec<NvmlDeviceInfo>,
    cards: Vec<NvmlCard>,
    reading: Mutex<Option<NvmlReading>>,
    asked: Mutex<Vec<String>>,
}

impl FakeNvml {
    /// NVML seeing exactly `devices`.
    pub fn new(devices: Vec<NvmlDeviceInfo>) -> Self {
        Self {
            devices,
            ..Self::default()
        }
    }

    /// NVML listing `cards` by PCI address, for [`NvmlSource::card_by_pci`].
    pub fn with_cards(cards: Vec<NvmlCard>) -> Self {
        Self {
            cards,
            ..Self::default()
        }
    }

    /// What [`NvmlSource::reading`] returns from now on.
    pub fn set_reading(&self, reading: NvmlReading) {
        *self.reading.lock().unwrap_or_else(PoisonError::into_inner) = Some(reading);
    }

    /// Every UUID or PCI address a query named, in order.
    pub fn asked(&self) -> Vec<String> {
        self.asked
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    fn ask(&self, uuid: &str) {
        self.asked
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(uuid.to_owned());
    }
}

impl NvmlSource for FakeNvml {
    fn device_count(&self) -> Result<u32, GpuError> {
        Ok(u32::try_from(self.devices.len()).unwrap_or(u32::MAX))
    }

    fn driver_version(&self) -> Result<String, GpuError> {
        Ok("580.00".to_owned())
    }

    fn device(&self, uuid: &str) -> Result<Option<NvmlDeviceInfo>, GpuError> {
        self.ask(uuid);
        Ok(self.devices.iter().find(|d| d.uuid == uuid).cloned())
    }

    fn card_by_pci(&self, pci: PciAddress) -> Result<Option<NvmlCard>, GpuError> {
        self.ask(&pci.to_string());
        Ok(self.cards.iter().find(|c| c.pci == pci).cloned())
    }

    fn reading(&self, uuid: &str, _pid: u32) -> Result<NvmlReading, GpuError> {
        self.ask(uuid);
        self.reading
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .ok_or_else(|| GpuError::Nvml {
                call: "fake reading",
                message: "no reading set".to_owned(),
            })
    }
}

/// One copy the fake device performed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FakeCopy {
    /// Which way it went.
    pub direction: Direction,
    /// Bytes copied.
    pub bytes: usize,
    /// Where in the device buffer it started.
    pub device_offset: usize,
}

/// A device buffer of the fake device: plain host bytes. Its size counts against the device's
/// live bytes until it is dropped.
#[derive(Debug)]
pub struct FakeBuffer {
    bytes: Vec<u8>,
    live: Arc<AtomicU64>,
}

impl FakeBuffer {
    /// The buffer's contents.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

impl Drop for FakeBuffer {
    fn drop(&mut self) {
        self.live
            .fetch_sub(self.bytes.len() as u64, Ordering::SeqCst);
    }
}

/// A pinned block of the fake device; like the real one, an upload block refuses reads.
#[derive(Debug)]
pub struct FakePinned {
    bytes: Vec<u8>,
    dir: Direction,
}

/// Completion of a fake copy; copies complete at once.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FakeEvent(pub u64);

#[derive(Debug, Default)]
struct FakeDeviceState {
    copies: Vec<FakeCopy>,
    pinned_allocations: usize,
}

/// A [`DeviceBackend`] in host memory that logs every copy and counts live device bytes.
#[derive(Debug)]
pub struct FakeDevice {
    free: u64,
    total: u64,
    live: Arc<AtomicU64>,
    refuse_alloc: AtomicBool,
    state: Mutex<FakeDeviceState>,
}

impl Default for FakeDevice {
    fn default() -> Self {
        Self::new(8 << 30, 12 << 30)
    }
}

impl FakeDevice {
    /// A device reporting `free` of `total` bytes.
    pub fn new(free: u64, total: u64) -> Self {
        Self {
            free,
            total,
            live: Arc::default(),
            refuse_alloc: AtomicBool::new(false),
            state: Mutex::default(),
        }
    }

    /// Every copy so far, in order.
    pub fn copies(&self) -> Vec<FakeCopy> {
        self.state().copies.clone()
    }

    /// How many pinned blocks were ever allocated.
    pub fn pinned_allocations(&self) -> usize {
        self.state().pinned_allocations
    }

    /// Device bytes allocated and not yet dropped.
    pub fn live_bytes(&self) -> u64 {
        self.live.load(Ordering::SeqCst)
    }

    /// While set, every device allocation fails with [`GpuError::OutOfMemory`].
    pub fn refuse_allocations(&self, refuse: bool) {
        self.refuse_alloc.store(refuse, Ordering::SeqCst);
    }

    fn state(&self) -> MutexGuard<'_, FakeDeviceState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn log(&self, direction: Direction, bytes: usize, device_offset: usize) -> FakeEvent {
        let mut state = self.state();
        state.copies.push(FakeCopy {
            direction,
            bytes,
            device_offset,
        });
        FakeEvent(state.copies.len() as u64)
    }
}

impl DeviceBackend for FakeDevice {
    type Buffer = FakeBuffer;
    type Event = FakeEvent;
    type Pinned = FakePinned;

    fn alloc(&self, bytes: usize) -> Result<FakeBuffer, GpuError> {
        if self.refuse_alloc.load(Ordering::SeqCst) {
            return Err(GpuError::OutOfMemory { bytes });
        }
        self.live.fetch_add(bytes as u64, Ordering::SeqCst);
        Ok(FakeBuffer {
            bytes: vec![0; bytes],
            live: Arc::clone(&self.live),
        })
    }

    fn buffer_len(&self, buffer: &FakeBuffer) -> usize {
        buffer.bytes.len()
    }

    fn alloc_pinned(
        &self,
        _token: CopyToken,
        bytes: usize,
        dir: Direction,
    ) -> Result<FakePinned, GpuError> {
        self.state().pinned_allocations += 1;
        Ok(FakePinned {
            bytes: vec![0; bytes],
            dir,
        })
    }

    fn write_pinned(
        &self,
        _token: CopyToken,
        dst: &mut FakePinned,
        src: &[u8],
    ) -> Result<(), GpuError> {
        check_fits(src.len(), 0, dst.bytes.len())?;
        dst.bytes[..src.len()].copy_from_slice(src);
        Ok(())
    }

    fn read_pinned<'a>(
        &self,
        _token: CopyToken,
        src: &'a FakePinned,
    ) -> Result<&'a [u8], GpuError> {
        match src.dir {
            Direction::Upload => Err(GpuError::WriteCombinedRead),
            Direction::Download => Ok(&src.bytes),
        }
    }

    fn upload(
        &self,
        _token: CopyToken,
        src: &FakePinned,
        span: CopySpan,
        dst: &mut FakeBuffer,
    ) -> Result<FakeEvent, GpuError> {
        let CopySpan {
            len,
            device_offset: offset,
        } = span;
        check_fits(len, 0, src.bytes.len())?;
        check_fits(len, offset, dst.bytes.len())?;
        dst.bytes[offset..offset + len].copy_from_slice(&src.bytes[..len]);
        Ok(self.log(Direction::Upload, len, offset))
    }

    fn download(
        &self,
        _token: CopyToken,
        src: &FakeBuffer,
        span: CopySpan,
        dst: &mut FakePinned,
    ) -> Result<FakeEvent, GpuError> {
        let CopySpan {
            len,
            device_offset: start,
        } = span;
        check_fits(len, start, src.bytes.len())?;
        check_fits(len, 0, dst.bytes.len())?;
        dst.bytes[..len].copy_from_slice(&src.bytes[start..start + len]);
        Ok(self.log(Direction::Download, len, start))
    }

    fn synchronize(&self, _event: &FakeEvent) -> Result<(), GpuError> {
        Ok(())
    }

    fn mem_info(&self) -> Result<(u64, u64), GpuError> {
        Ok((self.free, self.total))
    }
}

/// A [`MemoryProbe`] whose measured bytes the test sets.
#[derive(Debug, Default)]
pub struct FakeMemoryProbe(AtomicU64);

impl FakeMemoryProbe {
    /// Measures `bytes` until changed.
    pub fn new(bytes: u64) -> Self {
        Self(AtomicU64::new(bytes))
    }

    /// What the allocator holds from now on.
    pub fn set(&self, bytes: u64) {
        self.0.store(bytes, Ordering::SeqCst);
    }
}

impl MemoryProbe for FakeMemoryProbe {
    fn bytes(&self) -> Result<u64, GpuError> {
        Ok(self.0.load(Ordering::SeqCst))
    }
}

/// One [`RuntimeEvents`] call, as recorded by [`RecordingEvents`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelEvent {
    /// `vram_overrun(model)`.
    Overrun(String),
    /// `model_loaded(model, loaded)`.
    Loaded(String, bool),
}

/// [`RuntimeEvents`] that keeps every call, in order.
#[derive(Debug, Default)]
pub struct RecordingEvents(Mutex<Vec<ModelEvent>>);

impl RecordingEvents {
    /// Every event so far.
    pub fn events(&self) -> Vec<ModelEvent> {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    fn push(&self, e: ModelEvent) {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(e);
    }
}

impl RuntimeEvents for RecordingEvents {
    fn vram_overrun(&self, model: &ModelId) {
        self.push(ModelEvent::Overrun(model.as_str().to_owned()));
    }

    fn model_loaded(&self, model: &ModelId, loaded: bool) {
        self.push(ModelEvent::Loaded(model.as_str().to_owned(), loaded));
    }
}
