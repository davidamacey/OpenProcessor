package io.github.davidamacey.cropwright.space

import android.app.Activity
import android.app.PendingIntent
import android.content.Intent
import android.content.IntentSender
import androidx.activity.ComponentActivity
import androidx.activity.compose.LocalActivityResultRegistryOwner
import androidx.activity.compose.setContent
import androidx.activity.result.ActivityResultRegistry
import androidx.activity.result.ActivityResultRegistryOwner
import androidx.activity.result.contract.ActivityResultContract
import androidx.compose.runtime.CompositionLocalProvider
import androidx.core.app.ActivityOptionsCompat
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import androidx.lifecycle.viewmodel.compose.viewModel
import androidx.test.core.app.ActivityScenario
import androidx.test.core.app.ApplicationProvider
import androidx.test.ext.junit.runners.AndroidJUnit4
import io.github.davidamacey.cropwright.backup.AssetRef
import io.github.davidamacey.cropwright.backup.MediaItem
import io.github.davidamacey.cropwright.backup.MediaKind
import io.github.davidamacey.cropwright.core.BackupInterface
import io.github.davidamacey.cropwright.core.CancelToken
import io.github.davidamacey.cropwright.core.Core
import io.github.davidamacey.cropwright.core.StubScenario
import java.io.File
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.launch
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

/** A registry that launches nothing: the test plays the system and answers the question itself. */
private class AnsweringRegistry : ActivityResultRegistry() {
  @Volatile var launchedCode: Int? = null

  @Volatile var launches = 0

  override fun <I, O> onLaunch(
    requestCode: Int,
    contract: ActivityResultContract<I, O>,
    input: I,
    options: ActivityOptionsCompat?,
  ) {
    launchedCode = requestCode
    launches++
  }
}

/** What a ViewModel of the Backup tab holds: the bridge and a deletion that waits on it. */
private class DeletionHost(
  core: BackupInterface,
  request: IntentSender,
  item: MediaItem,
) : ViewModel() {
  val bridge = ConfirmBridge()
  val outcome = MutableStateFlow<PhoneDeletion?>(null)

  init {
    val requests =
      object : TrashRequests {
        override fun request(items: List<MediaItem>) = request

        override fun remaining(items: List<MediaItem>) = emptySet<String>()
      }
    val assets =
      object : PhoneAssets {
        override suspend fun resolve(refs: Set<String>) = mapOf(AssetRef.of(item) to item)

        override suspend fun refsIn(folders: Set<String>) = emptySet<String>()
      }
    val deleter = MediaStoreDeleter(requests, bridge, Dispatchers.Default)
    val phone = PhoneDeleter(core, assets, deleter, ::CancelToken, Dispatchers.IO)
    viewModelScope.launch { outcome.value = phone.delete(listOf(AssetRef.of(item)), proving = false) {} }
  }
}

/**
 * The trash question outlives the activity: it is asked, the activity is recreated while the system's dialog is open,
 * and the answer then resumes the deletion that was waiting.
 * https://developer.android.com/training/basics/intents/result#test
 */
@RunWith(AndroidJUnit4::class)
class TrashConfirmRecreateTest {
  private val registry = AnsweringRegistry()
  private lateinit var host: DeletionHost

  private fun show(activity: ComponentActivity) {
    val context = ApplicationProvider.getApplicationContext<android.content.Context>()
    val request = PendingIntent.getActivity(context, 0, Intent(), PendingIntent.FLAG_IMMUTABLE).intentSender
    val folder = File(context.cacheDir, "trash-confirm")
    val core =
      Core
        .openStub(File(folder, "data").path, File(folder, "cache").path, "test-device", StubScenario.FULL)
        .backup()
    val item = MediaItem("external_primary", MediaKind.Image, 7, 1, 1, 1, 1, "DCIM/Camera/", false)
    val owner =
      object : ActivityResultRegistryOwner {
        override val activityResultRegistry = registry
      }
    activity.setContent {
      CompositionLocalProvider(LocalActivityResultRegistryOwner provides owner) {
        val model = viewModel<DeletionHost> { DeletionHost(core, request, item) }
        host = model
        ConfirmAttach(model.bridge)
      }
    }
  }

  private fun waitFor(
    what: String,
    condition: () -> Boolean,
  ) {
    val deadline = System.nanoTime() + 15_000_000_000L
    while (!condition()) {
      assertTrue("timed out waiting for $what", System.nanoTime() < deadline)
      Thread.sleep(50)
    }
  }

  @Test
  fun theAnswerAfterARecreationResumesTheWaitingDeletion() {
    ActivityScenario.launch(ComponentActivity::class.java).use { scenario ->
      scenario.onActivity { show(it) }
      waitFor("the system question to be launched") { registry.launchedCode != null }
      assertEquals(null, host.outcome.value) // still waiting for the person

      scenario.recreate()
      scenario.onActivity { show(it) }
      waitFor("the new screen to attach") { true }
      assertEquals("the question is not asked a second time", 1, registry.launches)
      assertEquals(null, host.outcome.value)

      registry.dispatchResult(checkNotNull(registry.launchedCode), Activity.RESULT_OK, Intent())
      waitFor("the deletion to finish") { host.outcome.value != null }

      assertEquals(
        1,
        host.outcome.value
          ?.deleted
          ?.size,
      )
      assertNotEquals(true, host.outcome.value?.declined)
    }
  }
}
