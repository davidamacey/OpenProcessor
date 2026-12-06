import XCTest

/// The HDR path in stub mode: every photo reads as the kind named by `-stub-hdr-kind` and its stored original is
/// the sample file (`-stub-hdr-sample`), so the viewer's decoding is checked on real HDR and SDR files. The samples
/// are public test files of libultrahdr (`Samples/NOTICE.txt`) and are bundled in this test target only.
@MainActor
final class HdrUITests: CropwrightUITestCase {
  static func sample(_ name: String, _ type: String) throws -> String {
    try XCTUnwrap(Bundle(for: HdrUITests.self).path(forResource: name, ofType: type), "the sample \(name)")
  }

  private func openViewer(sample: String, type: String, kind: String, cellular: Bool = false) throws
    -> XCUIApplication
  {
    var extra = ["-stub-hdr-sample", try Self.sample(sample, type), "-stub-hdr-kind", kind]
    if cellular { extra.append("-stub-cellular") }
    let app = launch(stubTabs("full", extra))
    openViewer(app)
    return app
  }

  /// The badge says what the decoder made of the file. A simulator has no HDR display and decodes every file as
  /// standard range (checked on the iOS 27 simulator with three gain-map files), so there the assertion is a
  /// device row of the gate.
  private func expectHdrBadge(_ app: XCUIApplication, _ message: String) throws {
    if element(app, "viewer.hdr").waitForExistence(timeout: 30) { return }
    #if targetEnvironment(simulator)
      throw XCTSkip("the simulator decodes no HDR: a device row (\(message))")
    #else
      XCTFail(message)
    #endif
  }

  func testAnHdrSampleOnAFreeNetworkShowsInHighDynamicRange() throws {
    let app = try openViewer(sample: "gainmap_hevc_16x16", type: "heic", kind: "gain_map")
    waitUntilGone(app.buttons["viewer.original"], timeout: 30)
    try expectHdrBadge(app, "the HDR badge")
  }

  func testAStandardRangeFileIsNeverReportedAsHdr() throws {
    let app = try openViewer(sample: "jpeg_image", type: "jpg", kind: "gain_map", cellular: true)
    let button = app.buttons["viewer.original"]
    XCTAssertTrue(button.waitForExistence(timeout: 15), "the original is offered")
    button.tap()
    waitUntilGone(button, timeout: 30)
    XCTAssertFalse(element(app, "viewer.hdr").exists, "an SDR file carries no HDR badge")
  }

  func testAnHdrSampleOnAMeteredNetworkWaitsForTheAsk() throws {
    let app = try openViewer(sample: "gainmap_hevc_16x16", type: "heic", kind: "gain_map", cellular: true)
    let ask = app.buttons["viewer.original"]
    XCTAssertTrue(ask.waitForExistence(timeout: 15), "the original is offered")
    XCTAssertTrue(ask.label.hasPrefix("Show HDR original"), "the button names HDR: \(ask.label)")
    XCTAssertFalse(element(app, "viewer.hdr").exists, "nothing loaded by itself")
    ask.tap()
    waitUntilGone(ask)
    try expectHdrBadge(app, "the HDR badge after the ask")
  }

  func testThePhonesOwnCopyShowsWithoutAskingEvenOnAMeteredNetwork() throws {
    let sample = try Self.sample("gainmap_hevc_16x16", "heic")
    let app = launch(
      stubTabs(
        "full", ["-stub-hdr-sample", sample, "-stub-hdr-kind", "gain_map", "-stub-cellular", "-stub-own-copy"]))
    openViewer(app)
    // The copy on the phone is the first source: the stored original is neither fetched nor offered.
    waitUntilGone(app.buttons["viewer.original"], timeout: 30)
    try expectHdrBadge(app, "the HDR badge from the phone's own copy")
  }
}
