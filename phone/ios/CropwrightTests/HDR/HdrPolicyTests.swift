import OPPhoneCore
import Testing

@testable import Cropwright

/// How the stored original of a photo comes to the screen: the server's `hdr_kind` and the network decide.
@Suite struct HdrPolicyTests {
  @Test(arguments: [PhotoHdr.gainMap, .pq, .hlg])
  func anHdrPhotoLoadsItsOriginalByItselfOnAFreeNetwork(kind: PhotoHdr) {
    #expect(HdrPolicy.plan(for: kind, link: .unmetered) == .load)
  }

  @Test(arguments: [PhotoHdr.gainMap, .pq, .hlg])
  func anHdrPhotoAsksFirstOnAMeteredNetwork(kind: PhotoHdr) {
    #expect(HdrPolicy.plan(for: kind, link: .metered) == .askFirst)
  }

  @Test(arguments: [LinkCost.unmetered, .metered])
  func aStandardRangePhotoKeepsThePreviewOnAnyNetwork(link: LinkCost) {
    #expect(HdrPolicy.plan(for: .sdr, link: link) == .standard)
  }

  @Test(arguments: [LinkCost.unmetered, .metered])
  func aPhotoTheServerHasNotReadYetIsTreatedAsStandard(link: LinkCost) {
    #expect(HdrPolicy.plan(for: nil, link: link) == .standard)
  }
}
