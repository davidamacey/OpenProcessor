//! Device selection on fakes of a host with two large cards and a smaller one: CUDA's default
//! `FASTEST_FIRST` order puts both large cards ahead of the small one, while nvidia-smi and NVML
//! number by PCI bus, so an index alone never proves a card.

use gpu_runtime::fake::{FakeCuda, FakeNvml};
use gpu_runtime::{
    CardRef, CudaCard, DeviceSelection, GpuError, NvmlCard, NvmlSource, PciAddress, SelectedDevice,
    VisibleDevices,
};

const BIG_A: &str = "GPU-aaaaaaaa-0000-0000-0000-000000000001";
const SMALL: &str = "GPU-bbbbbbbb-0000-0000-0000-000000000002";
const BIG_B: &str = "GPU-cccccccc-0000-0000-0000-000000000003";

fn pci(bus: u32) -> PciAddress {
    PciAddress {
        domain: 0,
        bus,
        device: 0,
    }
}

/// nvidia-smi index, PCI bus, UUID and name of each card, in PCI order.
const HOST: [(u32, u32, &str, &str); 3] = [
    (0, 0x03, BIG_A, "Big Card"),
    (1, 0x04, SMALL, "Small Card"),
    (2, 0x84, BIG_B, "Big Card"),
];

fn cuda_card(host: u32) -> CudaCard {
    let (_, bus, uuid, name) = HOST[host as usize];
    CudaCard {
        pci: pci(bus),
        uuid: uuid.to_owned(),
        name: name.to_owned(),
    }
}

/// CUDA's numbering after visibility: ordinal `i` is host card `order[i]`.
fn cuda(order: &[u32]) -> FakeCuda {
    FakeCuda::new(order.iter().map(|&h| cuda_card(h)).collect())
}

/// NVML seeing `hosts`, numbered from 0 in that order (a container renumbers).
fn nvml(hosts: &[u32]) -> FakeNvml {
    FakeNvml::with_cards(
        hosts
            .iter()
            .zip(0..)
            .map(|(&h, index)| {
                let card = cuda_card(h);
                NvmlCard {
                    index,
                    pci: card.pci,
                    uuid: card.uuid,
                    name: card.name,
                }
            })
            .collect(),
    )
}

fn env(cuda: Option<&str>, order: Option<&str>) -> VisibleDevices {
    VisibleDevices {
        cuda: cuda.map(str::to_owned),
        order: order.map(str::to_owned),
        ..VisibleDevices::default()
    }
}

fn run(
    sel: &DeviceSelection,
    e: &VisibleDevices,
    cuda: &FakeCuda,
    nvml: &FakeNvml,
) -> Result<SelectedDevice, GpuError> {
    sel.resolve(e, cuda, Some(nvml as &dyn NvmlSource))
}

#[test]
fn pci_order_and_index_one_is_the_small_card() {
    let n = nvml(&[0, 1, 2]);
    let d = run(
        &DeviceSelection::new(0),
        &env(Some("1"), Some("PCI_BUS_ID")),
        &cuda(&[1]),
        &n,
    )
    .unwrap();
    assert_eq!(d.host_index(), Some(1));
    assert_eq!(d.card().uuid, SMALL);
}

#[test]
fn a_declared_pci_bus_id_proves_the_card_whatever_the_numbering() {
    let n = nvml(&[0, 1, 2]);
    let mut sel = DeviceSelection::new(0);
    sel.declared = Some(CardRef::Pci(pci(0x84)));
    // FASTEST_FIRST: ordinal 0 is the first big card (bus 03), not the declared card at bus 84.
    let err = run(&sel, &env(None, None), &cuda(&[0, 2, 1]), &n).unwrap_err();
    assert!(matches!(err, GpuError::CardMismatch { .. }), "{err}");
    // Ordinal 1 in that numbering is the card at bus 84.
    sel.ordinal = 1;
    let d = run(&sel, &env(None, None), &cuda(&[0, 2, 1]), &n).unwrap();
    assert_eq!(d.card().uuid, BIG_B);
}

#[test]
fn an_index_in_the_default_cuda_order_is_refused_with_the_fix() {
    let n = nvml(&[0, 1, 2]);
    let mut sel = DeviceSelection::new(0);
    sel.declared = Some(CardRef::HostIndex(1));
    // CUDA_VISIBLE_DEVICES=1 with the default order is the second *fastest* card, host card 2.
    let err = run(&sel, &env(Some("1"), None), &cuda(&[2]), &n).unwrap_err();
    assert!(
        err.to_string().contains("CUDA_DEVICE_ORDER=PCI_BUS_ID"),
        "{err}"
    );
}

#[test]
fn a_card_the_caller_forbids_is_refused_and_none_is_forbidden_by_default() {
    let n = nvml(&[0, 1, 2]);
    let mut sel = DeviceSelection::new(0);
    assert!(sel.forbidden.is_none());
    assert!(run(&sel, &env(Some("0"), Some("PCI_BUS_ID")), &cuda(&[0]), &n).is_ok());
    sel.forbidden = Some(CardRef::HostIndex(0));
    let err = run(&sel, &env(Some("0"), Some("PCI_BUS_ID")), &cuda(&[0]), &n).unwrap_err();
    assert!(matches!(err, GpuError::RefusedHostCard { .. }), "{err}");
}

#[test]
fn a_host_index_cannot_be_proven_inside_a_container_so_it_fails_closed() {
    let n = nvml(&[2]);
    let mut sel = DeviceSelection::new(0);
    sel.forbidden = Some(CardRef::HostIndex(0));
    let e = VisibleDevices {
        nvidia: Some("2".to_owned()),
        in_container: true,
        ..VisibleDevices::default()
    };
    let err = run(&sel, &e, &cuda(&[2]), &n).unwrap_err();
    assert!(matches!(err, GpuError::UnverifiableDevice { .. }), "{err}");
}

#[test]
fn no_visible_device_is_a_typed_error() {
    let n = nvml(&[0, 1, 2]);
    let err = run(
        &DeviceSelection::new(0),
        &env(Some("none"), None),
        &cuda(&[]),
        &n,
    )
    .unwrap_err();
    assert!(matches!(err, GpuError::NoDevice { .. }), "{err}");
}
