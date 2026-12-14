//! The `gelu` area against the oracle and the emulation.

use cudakit::Error;
use gpu_nn::kernels::gelu::Gelu;
use gpu_nn::reference::elementwise::gelu_erf;
use gpu_nn::reference::emulate;

use crate::common::{passes, values};
use crate::device::{Host, hosts, in_place, open, widened};

fn run<T: Host>(runtime: &cudakit::Runtime<gpu_nn::kernels::NnKernels>) -> Result<(), Error> {
    let stream = runtime.stream();
    let kernel = Gelu::load(runtime)?;
    let input = hosts::<T>(&values(20_003, 7, -12.0, 12.0));
    let got = in_place::<T>(stream, &input, |x| kernel.erf(stream, x))?;
    let want = T::round(widened::<T>(&input).into_iter().map(gelu_erf));
    let name = format!("gelu_erf_{}", T::SUFFIX);
    passes(&name, "[-12, 12)", &T::compare(&got, &want));
    eprintln!(
        "{name} device against emulation: {:?}",
        T::compare(&got, &emulate::gelu_erf(&input))
    );
    Ok(())
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn gelu_through_libdevice_erff_agrees_with_the_oracle_in_both_precisions() -> Result<(), Error> {
    let runtime = open()?;
    run::<u16>(&runtime)?;
    run::<f32>(&runtime)
}
