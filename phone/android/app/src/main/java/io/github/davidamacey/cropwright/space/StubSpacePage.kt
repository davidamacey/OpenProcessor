package io.github.davidamacey.cropwright.space

/** One of the two screens of stub mode, with the state to show. */
sealed interface StubSpacePage {
  data class FreeUp(
    val state: SpaceUiState,
  ) : StubSpacePage

  data class Deleting(
    val state: DeleteSyncUiState,
  ) : StubSpacePage
}
