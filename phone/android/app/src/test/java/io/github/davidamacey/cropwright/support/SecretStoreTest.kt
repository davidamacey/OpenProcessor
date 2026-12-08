package io.github.davidamacey.cropwright.support

import androidx.datastore.preferences.core.PreferenceDataStoreFactory
import androidx.datastore.preferences.core.edit
import java.io.File
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Before
import org.junit.Test

/** "The credential store never returns a value without its key" (the lane's JVM test). */
class SecretStoreTest {
  private val scope = CoroutineScope(Dispatchers.IO + SupervisorJob())
  private lateinit var folder: File
  private val dataStore by lazy {
    PreferenceDataStoreFactory.create(
      scope = scope,
    ) { File(folder, "s.preferences_pb") }
  }
  private val key = newKey()

  private fun newKey(): SecretKey = KeyGenerator.getInstance("AES").apply { init(256) }.generateKey()

  private fun store(key: SecretKey = this.key) = EncryptedSecretStore(dataStore, AesGcmCipher { key })

  @Before
  fun setUp() {
    folder =
      File.createTempFile("secrets", "").apply {
        delete()
        mkdirs()
      }
  }

  @After
  fun tearDown() {
    scope.cancel()
    folder.deleteRecursively()
  }

  @Test
  fun aSecretComesBackWithItsKey() =
    runBlocking {
      store().write("device-key", "op_abc_secret")
      assertEquals("op_abc_secret", store().read("device-key"))
    }

  @Test
  fun nothingIsReturnedForAnAccountNeverWritten() =
    runBlocking {
      assertNull(store().read("device-key"))
    }

  @Test
  fun aSecretIsNeverStoredAsPlainText() =
    runBlocking {
      store().write("device-key", "op_abc_secret")
      val stored =
        dataStore.data
          .first()
          .asMap()
          .values
          .joinToString { it.toString() }
      assertFalse(stored.contains("op_abc_secret"))
      assertFalse(
        String(
          java.util.Base64
            .getDecoder()
            .decode(stored),
        ).contains("op_abc"),
      )
    }

  @Test
  fun withAnotherKeyNothingIsReturnedAndTheEntryIsForgotten() =
    runBlocking {
      store().write("device-key", "op_abc_secret")
      assertNull(store(newKey()).read("device-key"))
      // the right key finds nothing either: an entry nobody could read is not kept
      assertNull(store().read("device-key"))
    }

  @Test
  fun aSecretCopiedUnderAnotherAccountIsNotReadable() =
    runBlocking {
      store().write("device-key", "op_abc_secret")
      dataStore.edit { prefs ->
        val from = prefs.asMap().entries.single()
        prefs[EncryptedSecretStore.preferenceKey("device-id")] = from.value as String
      }
      assertNull(store().read("device-id"))
      assertNotNull(store().read("device-key"))
    }

  @Test
  fun aDamagedEntryIsNotReturned() =
    runBlocking {
      store().write("device-key", "op_abc_secret")
      dataStore.edit { prefs ->
        val k = EncryptedSecretStore.preferenceKey("device-key")
        val raw =
          java.util.Base64
            .getDecoder()
            .decode(prefs[k]!!)
        raw[raw.size - 1] = (raw[raw.size - 1].toInt() xor 1).toByte()
        prefs[k] =
          java.util.Base64
            .getEncoder()
            .encodeToString(raw)
      }
      assertNull(store().read("device-key"))
      assertNull(dataStore.data.first()[EncryptedSecretStore.preferenceKey("device-key")])
    }

  @Test
  fun removeForgetsTheSecret() =
    runBlocking {
      store().write("device-key", "op_abc_secret")
      store().remove("device-key")
      assertNull(store().read("device-key"))
    }

  @Test
  fun twoWritesOfTheSameSecretAreNotTheSameBytes() =
    runBlocking {
      store().write("a", "same")
      val first = dataStore.data.first()[EncryptedSecretStore.preferenceKey("a")]
      store().write("a", "same")
      val second = dataStore.data.first()[EncryptedSecretStore.preferenceKey("a")]
      assertNotNull(first)
      assertFalse(first == second)
    }
}
