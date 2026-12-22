import OPPhoneCore
import XCTest

@testable import Cropwright

/// The pairing step of `scripts/gate_e2e.sh`, inside the app: a simulator has no camera, so the text a scan gives
/// (`OP_GATE_CODE`, base64) is handed to the model where the scanner hands it. Everything after that is the app's
/// own: the real server, the pinned certificate, the keychain. The app stays connected for the walk's steps.
@MainActor
final class PairingGateTests: XCTestCase {
  func testAScannedCodeJoinsTheLibraryOnceItIsApproved() async throws {
    let encoded = try XCTUnwrap(ProcessInfo.processInfo.environment["OP_GATE_CODE"])
    let code = try XCTUnwrap(Data(base64Encoded: encoded).flatMap { String(bytes: $0, encoding: .utf8) })
    let model = AppModel(environment: .live(arguments: []))
    await model.useScanned(code)
    guard case .confirm = model.connect else { return XCTFail("the code did not open: \(model.connect)") }
    await model.joinPairing()
    XCTAssertEqual(model.phase, .ready, "\(model.connect)")
  }
}
