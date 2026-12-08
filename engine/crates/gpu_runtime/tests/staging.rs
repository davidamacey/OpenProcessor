//! Pinned staging on the fake card: bounded blocks, backpressure with a timeout, direction in the type.

#![expect(
    clippy::unwrap_used,
    reason = "helper functions outside #[test] fns: a failed setup must fail the test"
)]

use std::sync::Arc;
use std::time::Duration;

use gpu_runtime::fake::FakeDevice;
use gpu_runtime::{Direction, Download, GpuError, NoSink, PinnedPool, TransferSink, Upload};

#[derive(Default)]
struct Count(std::sync::Mutex<Vec<(Direction, u64)>>);

impl TransferSink for Count {
    fn pinned_copy(&self, direction: Direction, bytes: u64) {
        self.0.lock().unwrap().push((direction, bytes));
    }
}

const WAIT: Duration = Duration::from_millis(30);

#[test]
fn a_pool_hands_out_its_blocks_and_waits_a_bounded_time_for_one_back() {
    let dev = Arc::new(FakeDevice::default());
    let pool = PinnedPool::<_, Upload>::new(Arc::clone(&dev), 16, 2).unwrap();
    assert_eq!(dev.pinned_allocations(), 2);
    let a = pool.acquire(WAIT).unwrap();
    let _b = pool.acquire(WAIT).unwrap();
    assert_eq!(pool.available(), 0);
    assert!(matches!(
        pool.acquire(WAIT),
        Err(GpuError::PoolTimeout { .. })
    ));
    drop(a);
    assert!(pool.acquire(WAIT).is_ok());
}

#[test]
fn a_waiting_producer_gets_the_block_when_it_comes_back() {
    let dev = Arc::new(FakeDevice::default());
    let pool = Arc::new(PinnedPool::<_, Upload>::new(dev, 16, 1).unwrap());
    let held = pool.acquire(WAIT).unwrap();
    let waiter = {
        let pool = Arc::clone(&pool);
        std::thread::spawn(move || pool.acquire(Duration::from_secs(5)).is_ok())
    };
    std::thread::sleep(Duration::from_millis(20));
    drop(held);
    assert!(waiter.join().unwrap());
}

#[test]
fn an_empty_pool_is_refused() {
    let dev = Arc::new(FakeDevice::default());
    assert!(matches!(
        PinnedPool::<_, Upload>::new(Arc::clone(&dev), 0, 1),
        Err(GpuError::EmptyPool)
    ));
    assert!(matches!(
        PinnedPool::<_, Upload>::new(dev, 8, 0),
        Err(GpuError::EmptyPool)
    ));
}

#[test]
fn upload_all_stages_in_pieces_reports_each_and_fits_the_buffer() {
    let dev = Arc::new(FakeDevice::default());
    let pool = PinnedPool::<_, Upload>::new(Arc::clone(&dev), 10, 2).unwrap();
    let data: Vec<u8> = (0..25).collect();
    let mut buffer = dev_alloc(&dev, 25);
    let sink = Count::default();
    pool.upload_all(&data, &mut buffer, WAIT, &sink).unwrap();
    assert_eq!(buffer.bytes(), data.as_slice());
    assert_eq!(
        *sink.0.lock().unwrap(),
        vec![
            (Direction::Upload, 10),
            (Direction::Upload, 10),
            (Direction::Upload, 5)
        ]
    );
    // A buffer one byte short is refused, not truncated.
    let mut short = dev_alloc(&dev, 24);
    assert!(matches!(
        pool.upload_all(&data, &mut short, WAIT, &NoSink),
        Err(GpuError::CopyOutOfBounds { .. })
    ));
}

#[test]
fn a_download_block_reads_back_what_was_copied_and_an_upload_block_refuses() {
    let dev = Arc::new(FakeDevice::default());
    let up = PinnedPool::<_, Upload>::new(Arc::clone(&dev), 8, 1).unwrap();
    let down = PinnedPool::<_, Download>::new(Arc::clone(&dev), 8, 1).unwrap();
    let mut buffer = dev_alloc(&dev, 8);
    let mut block = up.acquire(WAIT).unwrap();
    block.fill_from(&[1, 2, 3, 4]).unwrap();
    block.upload(&mut buffer, 2, &NoSink).unwrap();
    let mut back = down.acquire(WAIT).unwrap();
    back.download(&buffer, 0..8, &NoSink).unwrap();
    assert_eq!(back.as_slice().unwrap(), &[0, 0, 1, 2, 3, 4, 0, 0]);
    assert!(block.fill_from(&[0; 9]).is_err(), "more than a block holds");
}

fn dev_alloc(dev: &FakeDevice, bytes: usize) -> gpu_runtime::fake::FakeBuffer {
    gpu_runtime::DeviceBackend::alloc(dev, bytes).unwrap()
}
