//! A photo's picture through the cache: a hit is a file, a miss is fetched, stored and returned
//! (`GET .../phone/photos/{image_id}/thumbnail` and `/preview`; the server answers 410
//! `photo_withheld` with no byte for a photo outside the phone's view).

use std::path::PathBuf;

use super::{ApiClient, CancelToken, ClientError, Route};
use crate::cache::{Cache, Variant};

impl Variant {
    /// The route that serves this file of `image_id`.
    #[must_use]
    pub fn route(self, image_id: &str) -> Route<'_> {
        match self {
            Self::Thumbnail => Route::Thumbnail(image_id),
            Self::Preview => Route::Preview(image_id),
            Self::Original => Route::Original(image_id),
            Self::Motion => Route::Member(image_id, "motion"),
            Self::Edited => Route::Member(image_id, "edited"),
        }
    }
}

impl ApiClient {
    /// The file of a picture of `image_id`.
    ///
    /// # Errors
    ///
    /// [`ClientError`]; a withheld photo is a [`ClientError::Refused`] with the served sentence. A
    /// picture the cache cannot hold (larger than its cap) is an [`ClientError::Protocol`].
    pub async fn picture(
        &self,
        cache: &Cache,
        variant: Variant,
        image_id: &str,
        cancel: &CancelToken,
    ) -> Result<PathBuf, ClientError> {
        let cache_failed = |e: crate::cache::CacheError| ClientError::Protocol(e.to_string());
        if let Some(path) = cache.get(variant, image_id).map_err(cache_failed)? {
            return Ok(path);
        }
        let bytes = self.call_bytes(variant.route(image_id), cancel).await?;
        cache
            .put(variant, image_id, &bytes)
            .map_err(cache_failed)?
            .ok_or_else(|| ClientError::Protocol("the picture is larger than the cache".into()))
    }
}
