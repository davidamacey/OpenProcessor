package io.github.davidamacey.cropwright.support

import androidx.datastore.core.DataStore
import androidx.datastore.preferences.core.Preferences
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.stringPreferencesKey
import java.security.GeneralSecurityException
import java.util.Base64
import javax.crypto.Cipher
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.withContext

/** Where the app keeps its secrets: the device key's secret, the device id and the pending sign-in. */
interface SecretStore {
  suspend fun read(account: String): String?

  suspend fun write(
    account: String,
    value: String,
  )

  suspend fun remove(account: String)
}

/** The names the app stores its secrets under. */
object SecretAccount {
  const val DEVICE_KEY = "device-key"
  const val DEVICE_ID = "device-id"
  const val PENDING_SIGN_IN = "pending-sign-in"
}

/** AES-256-GCM with an authenticated account name: a blob moved to another account does not open. */
class AesGcmCipher(
  private val key: () -> SecretKey,
) {
  /** The blob is the random nonce the platform made, then the ciphertext and its tag. */
  fun encrypt(
    plain: ByteArray,
    account: String,
  ): ByteArray {
    val cipher = Cipher.getInstance(TRANSFORMATION)
    cipher.init(Cipher.ENCRYPT_MODE, key())
    cipher.updateAAD(account.toByteArray())
    return cipher.iv + cipher.doFinal(plain)
  }

  /** `null` when the key is not the one that sealed it, the blob was changed, or the key is gone. */
  fun decrypt(
    blob: ByteArray,
    account: String,
  ): ByteArray? {
    if (blob.size <= NONCE_BYTES) return null
    return try {
      val cipher = Cipher.getInstance(TRANSFORMATION)
      cipher.init(Cipher.DECRYPT_MODE, key(), GCMParameterSpec(TAG_BITS, blob, 0, NONCE_BYTES))
      cipher.updateAAD(account.toByteArray())
      cipher.doFinal(blob, NONCE_BYTES, blob.size - NONCE_BYTES)
    } catch (_: GeneralSecurityException) {
      null
    }
  }

  private companion object {
    const val TRANSFORMATION = "AES/GCM/NoPadding"
    const val NONCE_BYTES = 12
    const val TAG_BITS = 128
  }
}

/**
 * Secrets in a DataStore, each sealed by [AesGcmCipher] with a key that lives in the Android Keystore and never
 * leaves the device ([KeystoreKey]). A value is never returned without its key; an entry no key opens (a
 * restored backup, a reset lock screen, a damaged file) is forgotten, so the person signs in again.
 * https://developer.android.com/privacy-and-security/keystore
 */
class EncryptedSecretStore(
  private val dataStore: DataStore<Preferences>,
  private val cipher: AesGcmCipher,
) : SecretStore {
  override suspend fun read(account: String): String? {
    val key = preferenceKey(account)
    val stored = dataStore.data.first()[key] ?: return null
    val plain =
      withContext(Dispatchers.IO) {
        try {
          cipher.decrypt(Base64.getDecoder().decode(stored), account)
        } catch (_: IllegalArgumentException) {
          null
        }
      }
    if (plain == null) remove(account)
    return plain?.toString(Charsets.UTF_8)
  }

  override suspend fun write(
    account: String,
    value: String,
  ) {
    val sealed =
      withContext(
        Dispatchers.IO,
      ) { Base64.getEncoder().encodeToString(cipher.encrypt(value.toByteArray(), account)) }
    dataStore.edit { it[preferenceKey(account)] = sealed }
  }

  override suspend fun remove(account: String) {
    dataStore.edit { it.remove(preferenceKey(account)) }
  }

  companion object {
    fun preferenceKey(account: String) = stringPreferencesKey("secret.$account")
  }
}

/** Plain values the app keeps beside the secrets: the server, the library. Nothing here opens anything. */
interface PlainStore {
  suspend fun get(key: String): String?

  suspend fun put(
    key: String,
    value: String,
  )

  suspend fun remove(key: String)
}

class DataStorePlainStore(
  private val dataStore: DataStore<Preferences>,
) : PlainStore {
  override suspend fun get(key: String): String? = dataStore.data.first()[stringPreferencesKey(key)]

  override suspend fun put(
    key: String,
    value: String,
  ) {
    dataStore.edit { it[stringPreferencesKey(key)] = value }
  }

  override suspend fun remove(key: String) {
    dataStore.edit { it.remove(stringPreferencesKey(key)) }
  }
}
