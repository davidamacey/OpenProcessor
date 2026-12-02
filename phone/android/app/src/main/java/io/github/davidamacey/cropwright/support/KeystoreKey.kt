package io.github.davidamacey.cropwright.support

import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import java.security.KeyStore
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey

/**
 * The AES key in the Android Keystore that seals the app's secrets. Its material cannot be read out of the
 * Keystore, so a copy of the app's files is useless on another device. It needs no screen unlock: a background
 * job reads the credential too.
 * https://developer.android.com/privacy-and-security/keystore
 */
object KeystoreKey {
  private const val PROVIDER = "AndroidKeyStore"
  private const val ALIAS = "cropwright.device-credential.v1"
  private const val KEY_BITS = 256

  fun get(): SecretKey {
    val store = KeyStore.getInstance(PROVIDER).apply { load(null) }
    (store.getKey(ALIAS, null) as? SecretKey)?.let { return it }
    val generator = KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, PROVIDER)
    generator.init(
      KeyGenParameterSpec
        .Builder(ALIAS, KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT)
        .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
        .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
        .setKeySize(KEY_BITS)
        .build(),
    )
    return generator.generateKey()
  }
}
