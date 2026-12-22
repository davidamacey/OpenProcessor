import AVFoundation
import SwiftUI

/// Whether the sheet can show the camera
/// (https://developer.apple.com/documentation/avfoundation/requesting-authorization-to-capture-and-save-media).
private enum CameraAccess {
  case missing, refused, allowed

  /// Asks the person the first time. In stub mode `-stub-camera denied` stands for a refusal.
  static func request(arguments: [String] = ProcessInfo.processInfo.arguments) async -> CameraAccess {
    if StubLaunch(arguments: arguments) != nil,
      StubLaunch.value(of: "-stub-camera", in: arguments) == "denied"
    {
      return .refused
    }
    guard AVCaptureDevice.default(for: .video) != nil else { return .missing }
    return await AVCaptureDevice.requestAccess(for: .video) ? .allowed : .refused
  }
}

/// The camera sheet that reads the QR code on the server's Phones page (`AVCaptureMetadataOutput`,
/// https://developer.apple.com/documentation/avfoundation/avcapturemetadataoutput).
struct QRScannerSheet: View {
  let onCode: (String) -> Void
  @Environment(\.dismiss) private var dismiss
  @Environment(\.openURL) private var openURL
  @State private var camera: CameraAccess?

  var body: some View {
    NavigationStack {
      content
        .navigationTitle("Scan QR code")
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
          ToolbarItem(placement: .cancellationAction) {
            Button("Cancel") { dismiss() }
              .accessibilityIdentifier("scan.cancel")
          }
        }
    }
    .task { camera = await CameraAccess.request() }
  }

  @ViewBuilder private var content: some View {
    switch camera {
    case nil:
      ProgressView()
    case .missing:
      ContentUnavailableView {
        Label("No camera", systemImage: "camera.slash")
      } description: {
        Text("This device has no camera to read the code with. Type the server's address instead.")
      }
    case .refused:
      ContentUnavailableView {
        Label("Camera access is off", systemImage: "camera.slash")
      } description: {
        Text("Allow the camera for Cropwright in Settings to read the code, or type your server's address.")
          .accessibilityIdentifier("scan.denied")
      } actions: {
        Button("Open Settings") {
          if let url = URL(string: UIApplication.openSettingsURLString) { openURL(url) }
        }
        .buttonStyle(.borderedProminent)
        .accessibilityIdentifier("scan.settings")
        Button("Type the address") { dismiss() }
          .accessibilityIdentifier("scan.type")
      }
    case .allowed:
      QRCameraView(onCode: onCode)
        .ignoresSafeArea()
        .accessibilityLabel("Camera view for the QR code")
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
