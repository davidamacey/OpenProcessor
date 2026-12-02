import AVFoundation
import SwiftUI

/// The camera sheet that reads the QR code on the server's Phones page (`AVCaptureMetadataOutput`,
/// https://developer.apple.com/documentation/avfoundation/avcapturemetadataoutput).
struct QRScannerSheet: View {
  let onCode: (String) -> Void
  @Environment(\.dismiss) private var dismiss

  var body: some View {
    NavigationStack {
      Group {
        if AVCaptureDevice.default(for: .video) == nil {
          ContentUnavailableView {
            Label("No camera", systemImage: "camera.slash")
          } description: {
            Text("This device has no camera to read the code with. Type the server's address instead.")
          }
        } else {
          QRCameraView(onCode: onCode)
            .ignoresSafeArea()
            .accessibilityLabel("Camera view for the QR code")
        }
      }
      .navigationTitle("Scan QR code")
      .navigationBarTitleDisplayMode(.inline)
      .toolbar {
        ToolbarItem(placement: .cancellationAction) {
          Button("Cancel") { dismiss() }
            .accessibilityIdentifier("scan.cancel")
        }
      }
    }
  }
}

private struct QRCameraView: UIViewControllerRepresentable {
  let onCode: (String) -> Void

  func makeUIViewController(context: Context) -> QRCameraController {
    let controller = QRCameraController()
    controller.onCode = onCode
    return controller
  }

  func updateUIViewController(_ controller: QRCameraController, context: Context) {}
}

private final class QRCameraController: UIViewController, AVCaptureMetadataOutputObjectsDelegate {
  var onCode: ((String) -> Void)?
  private let session = AVCaptureSession()
  private var delivered = false

  override func viewDidLoad() {
    super.viewDidLoad()
    guard let camera = AVCaptureDevice.default(for: .video),
      let input = try? AVCaptureDeviceInput(device: camera), session.canAddInput(input)
    else { return }
    session.addInput(input)
    let output = AVCaptureMetadataOutput()
    guard session.canAddOutput(output) else { return }
    session.addOutput(output)
    output.setMetadataObjectsDelegate(self, queue: .main)
    output.metadataObjectTypes = [.qr]
    let preview = AVCaptureVideoPreviewLayer(session: session)
    preview.videoGravity = .resizeAspectFill
    preview.frame = view.bounds
    view.layer.addSublayer(preview)
  }

  override func viewWillAppear(_ animated: Bool) {
    super.viewWillAppear(animated)
    // `startRunning` blocks, so it runs off the main thread; the session is only touched there and here.
    nonisolated(unsafe) let session = session
    DispatchQueue.global(qos: .userInitiated).async { session.startRunning() }
  }

  override func viewWillDisappear(_ animated: Bool) {
    super.viewWillDisappear(animated)
    session.stopRunning()
  }

  override func viewDidLayoutSubviews() {
    super.viewDidLayoutSubviews()
    view.layer.sublayers?.forEach { $0.frame = view.bounds }
  }

  /// Called on the main queue (`setMetadataObjectsDelegate(_, queue: .main)`).
  nonisolated func metadataOutput(
    _ output: AVCaptureMetadataOutput, didOutput objects: [AVMetadataObject], from connection: AVCaptureConnection
  ) {
    let code = (objects.first as? AVMetadataMachineReadableCodeObject)?.stringValue
    MainActor.assumeIsolated { deliver(code) }
  }

  private func deliver(_ code: String?) {
    guard !delivered, let code else { return }
    delivered = true
    onCode?(code)
  }
}
