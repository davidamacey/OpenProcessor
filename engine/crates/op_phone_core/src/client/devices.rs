//! Configuration, the device report and the device connect's token call
//! (`INTERFACE.md` sections 9 and 9a).

use serde::Deserialize;

use super::{ApiClient, CancelToken, ClientError, Route};
use crate::wire::{
    DevicePairingClaim, DevicePairingCode, DevicePairingPreview, DeviceReport, DeviceTokenRequest,
    PhoneConfig, PhoneDevice,
};

/// What the app needs of the answer to the code exchange: the key's secret. The rest of chapter
/// 13's `ApiKeyCreated` (the key's description) is the server's own and is ignored here.
#[derive(Clone, Deserialize)]
pub struct DeviceKey {
    /// `op_<prefix>_<secret>`, shown once; the shell puts it in the keychain.
    pub secret: String,
}

impl std::fmt::Debug for DeviceKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("DeviceKey(..)")
    }
}

impl ApiClient {
    /// `GET .../phone/config`: the upload address, the limits, the cache default and the served
    /// refusal sentences.
    ///
    /// # Errors
    ///
    /// [`ClientError`].
    pub async fn config(&self, cancel: &CancelToken) -> Result<PhoneConfig, ClientError> {
        let none: Option<&()> = None;
        self.call(Route::Config, none, cancel).await
    }

    /// `PUT .../phone/devices/{device_id}`: register or update this device after a run.
    ///
    /// # Errors
    ///
    /// [`ClientError`].
    pub async fn put_device(
        &self,
        report: &DeviceReport,
        cancel: &CancelToken,
    ) -> Result<PhoneDevice, ClientError> {
        self.call(Route::PutDevice, Some(report), cancel).await
    }

    /// `POST /curation/auth/device/token`: trade the one-time code and its verifier for the key.
    /// The code is single use, so the call is never repeated.
    ///
    /// # Errors
    ///
    /// [`ClientError`]; a 401 `device_code_invalid` is a [`ClientError::Refused`].
    pub async fn exchange_code(
        &self,
        request: &DeviceTokenRequest,
        cancel: &CancelToken,
    ) -> Result<DeviceKey, ClientError> {
        self.call(Route::DeviceToken, Some(request), cancel).await
    }

    /// `POST /curation/auth/device/pairing/preview`: whose account and which library the code from the
    /// signed-in computer joins, shown before the person confirms.
    ///
    /// # Errors
    ///
    /// [`ClientError`]; an unknown, claimed or expired code is a [`ClientError::Refused`]
    /// (`device_code_invalid`).
    pub async fn pairing_preview(
        &self,
        request: &DevicePairingCode,
        cancel: &CancelToken,
    ) -> Result<DevicePairingPreview, ClientError> {
        self.call(Route::PairingPreview, Some(request), cancel)
            .await
    }

    /// `POST /curation/auth/device/pairing/claim`: ask to join; the computer then shows this phone's
    /// name. Sent once.
    ///
    /// # Errors
    ///
    /// [`ClientError`]; a second claim is a [`ClientError::Refused`] (`device_code_invalid`).
    pub async fn pairing_claim(
        &self,
        request: &DevicePairingClaim,
        cancel: &CancelToken,
    ) -> Result<(), ClientError> {
        self.call_empty(Route::PairingClaim, Some(request), cancel)
            .await
    }

    /// `POST /curation/auth/device/pairing/token`: one poll for the key (RFC 8628 section 3.5). The
    /// shell repeats it every few seconds while the answer is `authorization_pending`, waits longer on
    /// `slow_down`, and stops on `access_denied`, `expired_token` or `device_code_invalid`.
    ///
    /// # Errors
    ///
    /// [`ClientError`]; each of those answers is a [`ClientError::Refused`] with its code.
    pub async fn pairing_token(
        &self,
        request: &DeviceTokenRequest,
        cancel: &CancelToken,
    ) -> Result<DeviceKey, ClientError> {
        self.call(Route::PairingToken, Some(request), cancel).await
    }
}
