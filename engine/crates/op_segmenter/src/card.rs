//! The card the model is loaded on, through NVML: its UUID and its free memory. The library is loaded at
//! run time (<https://docs.rs/nvml-wrapper/0.13.0/nvml_wrapper/struct.Nvml.html>) and no CUDA context is
//! made, so a model that is not loaded takes no memory of the card.

use nvml_wrapper::Nvml;
use nvml_wrapper::error::NvmlError;
use op_segment::Card;

/// Why the card cannot be read.
#[derive(Debug, thiserror::Error)]
pub enum CardError {
    /// The library or one of its calls failed.
    #[error("NVML cannot be used: {0}")]
    Nvml(#[from] NvmlError),
    /// Which of the cards CUDA's device 0 is cannot be told.
    #[error(
        "the card cannot be named: NVML sees {0} cards; set CUDA_VISIBLE_DEVICES to the UUID of one"
    )]
    Unnamed(u32),
    /// The environment shows the process no card.
    #[error("CUDA_VISIBLE_DEVICES shows no card")]
    Hidden,
}

/// The card CUDA's device 0 is.
pub struct NvmlCard {
    nvml: Nvml,
    uuid: String,
}

impl NvmlCard {
    /// The card of device 0 under `visible`, the value of `CUDA_VISIBLE_DEVICES`: the UUID it names
    /// first, else the only card NVML sees (a container is given one).
    ///
    /// # Errors
    ///
    /// [`CardError`].
    pub fn open(visible: Option<&str>) -> Result<Self, CardError> {
        let named = first_visible(visible)?;
        let nvml = Nvml::init()?;
        let uuid = match named {
            Some(uuid) => nvml.device_by_uuid(uuid)?.uuid()?,
            None => match nvml.device_count()? {
                1 => nvml.device_by_index(0)?.uuid()?,
                seen => return Err(CardError::Unnamed(seen)),
            },
        };
        Ok(Self { nvml, uuid })
    }

    /// `GPU-...`.
    #[must_use]
    pub fn uuid(&self) -> &str {
        &self.uuid
    }
}

impl Card for NvmlCard {
    fn free_bytes(&self) -> Result<u64, String> {
        self.nvml
            .device_by_uuid(self.uuid.as_str())
            .and_then(|device| device.memory_info())
            .map(|memory| memory.free)
            .map_err(|e| format!("NVML: {e}"))
    }
}

/// The place of a card that cannot be read.
pub struct NoCard;

impl Card for NoCard {
    fn free_bytes(&self) -> Result<u64, String> {
        Err("the card cannot be read".to_owned())
    }
}

/// The UUID `visible` names device 0 by, where it does.
fn first_visible(visible: Option<&str>) -> Result<Option<&str>, CardError> {
    let first = visible.and_then(|all| all.split(',').next()).map(str::trim);
    match first {
        Some("" | "-1") => Err(CardError::Hidden),
        Some(id) if id.starts_with("GPU-") => Ok(Some(id)),
        _ => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_0_is_the_uuid_named_first_or_the_one_card() {
        assert!(matches!(first_visible(None), Ok(None)));
        assert!(matches!(first_visible(Some("0")), Ok(None)));
        assert!(matches!(
            first_visible(Some("GPU-aa, GPU-bb")),
            Ok(Some("GPU-aa"))
        ));
        for hidden in ["", "-1"] {
            assert!(matches!(
                first_visible(Some(hidden)),
                Err(CardError::Hidden)
            ));
        }
    }
}
