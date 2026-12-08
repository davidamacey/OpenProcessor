import OPPhoneCore
import Testing

@testable import Cropwright

/// How the stored original of a photo comes to the screen: the server's `hdr_kind` and the network decide.
@Suite struct HdrPolicyTests {
  @Test(arguments: [PhotoHdr.gainMap, .pq, .hlg])
  func anHdrPhotoLoadsItsOriginalByItselfOnAFreeNetwork(kind: PhotoHdr) {
    #expect(HdrPolicy.plan(for: kind, link: .unmetered, ownCopy: false) == .load)
  }

  @Test(arguments: [PhotoHdr.gainMap, .pq, .hlg])
  func anHdrPhotoAsksFirstOnAMeteredNetwork(kind: PhotoHdr) {
    #expect(HdrPolicy.plan(for: kind, link: .metered, ownCopy: false) == .askFirst)
  }

  @Test(arguments: [LinkCost.unmetered, .metered])
  func aStandardRangePhotoKeepsThePreviewOnAnyNetwork(link: LinkCost) {
    #expect(HdrPolicy.plan(for: .sdr, link: link, ownCopy: true) == .standard)
  }

  @Test(arguments: [LinkCost.unmetered, .metered])
  func aPhotoTheServerHasNotReadYetIsTreatedAsStandard(link: LinkCost) {
    #expect(HdrPolicy.plan(for: nil, link: link, ownCopy: true) == .standard)
  }

  @Test(arguments: [PhotoHdr.gainMap, .pq, .hlg], [LinkCost.unmetered, .metered])
  func anHdrPhotoThePhoneHoldsShowsItsOwnCopyOnAnyNetwork(kind: PhotoHdr, link: LinkCost) {
    #expect(HdrPolicy.plan(for: kind, link: link, ownCopy: true) == .own)
  }

  @Test func theSourceOrderIsTheOwnCopyThenTheOriginalByItselfOrOnRequest() {
    #expect(HdrPolicy.plan(for: .gainMap, link: .metered, ownCopy: true) == .own)
    #expect(HdrPolicy.plan(for: .gainMap, link: .unmetered, ownCopy: false) == .load)
    #expect(HdrPolicy.plan(for: .gainMap, link: .metered, ownCopy: false) == .askFirst)
  }
}
