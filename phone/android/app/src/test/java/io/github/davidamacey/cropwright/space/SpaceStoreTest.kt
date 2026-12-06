package io.github.davidamacey.cropwright.space

import io.github.davidamacey.cropwright.support.MemoryStore
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Test

@OptIn(ExperimentalCoroutinesApi::class)
class SpaceStoreTest {
  @Test
  fun theKeepFoldersAndTheFreedTotalAreKeptAndSignOutForgetsThem() =
    runTest {
      val store =
        SpaceStore(MemoryStore())
      store.chooseKept(setOf("DCIM/Camera/"))
      store.record(3, 300, 10)
      store.record(2, 200, 20)

      assertEquals(setOf("DCIM/Camera/"), store.keep())
      assertEquals(FreedLog(5, 500, 20), store.freed())

      store.forget()
      assertEquals(emptySet<String>(), store.keep())
      assertEquals(FreedLog(), store.freed())
    }
}
