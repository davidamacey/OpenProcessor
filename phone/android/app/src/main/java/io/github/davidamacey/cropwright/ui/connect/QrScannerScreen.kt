package io.github.davidamacey.cropwright.ui.connect

import android.Manifest
import android.content.pm.PackageManager
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.ImageAnalysis
import androidx.camera.mlkit.vision.MlKitAnalyzer
import androidx.camera.view.LifecycleCameraController
import androidx.camera.view.PreviewView
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Button
import androidx.compose.material3.CenterAlignedTopAppBar
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.google.mlkit.vision.barcode.BarcodeScannerOptions
import com.google.mlkit.vision.barcode.BarcodeScanning
import com.google.mlkit.vision.barcode.common.Barcode
import io.github.davidamacey.cropwright.R

/**
 * The camera that reads the QR code on the server's Phones page: CameraX's preview and its ML Kit analyzer with
 * the bundled barcode model, which runs without Google Play services
 * (https://developer.android.com/media/camera/camerax/mlkitanalyzer). The camera permission is asked for here and
 * nowhere else; a refusal leaves the typed address as the way in.
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun QrScannerScreen(
  onCode: (String) -> Unit,
  onClose: () -> Unit,
  modifier: Modifier = Modifier,
) {
  val context = LocalContext.current
  val hasCamera = remember { context.packageManager.hasSystemFeature(PackageManager.FEATURE_CAMERA_ANY) }
  var granted by remember {
    mutableStateOf(
      ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED,
    )
  }
  var refused by remember { mutableStateOf(false) }
  val asker =
    rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) {
      granted = it
      refused = !it
    }
  LaunchedEffect(hasCamera, granted) {
    if (hasCamera && !granted &&
      !refused
    ) {
      asker.launch(Manifest.permission.CAMERA)
    }
  }

  Scaffold(
    modifier = modifier,
    topBar = {
      CenterAlignedTopAppBar(
        title = { Text(stringResource(R.string.scan_title)) },
        navigationIcon = {
          IconButton(onClick = onClose, modifier = Modifier.testTag("scan.cancel")) {
            Icon(
              painterResource(R.drawable.ic_close),
              contentDescription = stringResource(R.string.scan_close),
            )
          }
        },
      )
    },
  ) { padding ->
    val inner = Modifier.fillMaxSize().padding(padding)
    when {
      !hasCamera -> {
        ScannerUnavailable(R.string.scan_no_camera, R.string.scan_no_camera_help, inner)
      }

      granted -> {
        CameraPreview(onCode, inner)
      }

      refused -> {
        ScannerUnavailable(R.string.scan_denied, R.string.scan_denied_help, inner) {
          Button(
            onClick = { asker.launch(Manifest.permission.CAMERA) },
          ) { Text(stringResource(R.string.scan_allow)) }
        }
      }
    }
  }
}

@Composable
internal fun ScannerUnavailable(
  title: Int,
  help: Int,
  modifier: Modifier,
  action: @Composable () -> Unit = {},
) {
  Column(
    modifier = modifier.padding(32.dp),
    horizontalAlignment = Alignment.CenterHorizontally,
    verticalArrangement = Arrangement.spacedBy(16.dp, Alignment.CenterVertically),
  ) {
    Icon(painterResource(R.drawable.ic_no_photography), contentDescription = null)
    Text(stringResource(title), style = MaterialTheme.typography.titleMedium, textAlign = TextAlign.Center)
    Text(stringResource(help), style = MaterialTheme.typography.bodyMedium, textAlign = TextAlign.Center)
    action()
  }
}

@Composable
private fun CameraPreview(
  onCode: (String) -> Unit,
  modifier: Modifier,
) {
  val context = LocalContext.current
  val lifecycleOwner = LocalLifecycleOwner.current
  val description = stringResource(R.string.scan_camera_view)
  val controller = remember { LifecycleCameraController(context) }
  val scanner =
    remember {
      BarcodeScanning.getClient(BarcodeScannerOptions.Builder().setBarcodeFormats(Barcode.FORMAT_QR_CODE).build())
    }
  DisposableEffect(lifecycleOwner) {
    val executor = ContextCompat.getMainExecutor(context)
    var delivered = false
    controller.setImageAnalysisAnalyzer(
      executor,
      MlKitAnalyzer(listOf(scanner), ImageAnalysis.COORDINATE_SYSTEM_ORIGINAL, executor) { result ->
        val text = result?.getValue(scanner)?.firstNotNullOfOrNull { it.rawValue }
        if (text != null && !delivered) {
          delivered = true
          onCode(text)
        }
      },
    )
    controller.bindToLifecycle(lifecycleOwner)
    onDispose {
      controller.unbind()
      scanner.close()
    }
  }
  AndroidView(
    factory = { PreviewView(it).apply { this.controller = controller } },
    modifier = modifier.semantics { contentDescription = description },
  )
}
