import OPPhoneCore
import Testing

@testable import Cropwright

private func request(_ id: String) -> TitleRequest {
  TitleRequest(
    memoryId: id, factsRevision: 3,
    facts: TitleFacts(
      kind: "trip", period: "June 2024", days: 3, places: ["Lisbon"], people: [], season: nil, events: []))
}

private final class FakeTitleCalls: TitleCalls, @unchecked Sendable {
  var asked = 0
  var sent: [[TitleDraft]] = []
  let memories: [TitleRequest]

  init(_ memories: [TitleRequest]) { self.memories = memories }

  func requests(cancel: CancelToken) async throws -> [TitleRequest] {
    asked += 1
    return memories
  }

  func sendDrafts(drafts: [TitleDraft], cancel: CancelToken) async throws -> TitleDraftResult {
    sent.append(drafts)
    return TitleDraftResult(stored: UInt32(drafts.count), refused: [])
  }
}

private struct FakeTitleWriter: TitleWriting {
  var ability: TitleAbility = .ready
  var lines: [String: String] = [:]

  func write(_ facts: TitleFacts) async throws -> String { lines[facts.kind] ?? "A good title" }
}

@Suite struct TitleDrafterTests {
  private func drafter(
    _ calls: FakeTitleCalls, _ writer: FakeTitleWriter, on: Bool = true, serverTakes: Bool = true
  ) -> TitleDrafter {
    TitleDrafter(calls: calls, writer: writer, isOn: { on }, serverTakes: serverTakes)
  }

  @Test func nothingIsAskedOrDraftedWhileTheSwitchIsOff() async throws {
    let calls = FakeTitleCalls([request("m1")])
    let outcome = try await drafter(calls, FakeTitleWriter(), on: false).run(cancel: CancelToken())
    #expect(outcome == .off)
    #expect(calls.asked == 0)
    #expect(calls.sent.isEmpty)
  }

  @Test func nothingIsAskedOrDraftedWhenTheServerConfigSaysItTakesNoDrafts() async throws {
    let calls = FakeTitleCalls([request("m1")])
    let outcome = try await drafter(calls, FakeTitleWriter(), serverTakes: false).run(cancel: CancelToken())
    #expect(outcome == .serverOff)
    #expect(calls.asked == 0, "the phone does not learn it from a refusal")
    #expect(calls.sent.isEmpty)
  }

  @Test func nothingIsAskedOrDraftedWhenTheDeviceCannotWriteTitles() async throws {
    let calls = FakeTitleCalls([request("m1")])
    let writer = FakeTitleWriter(ability: .unavailable("Apple Intelligence is turned off in Settings."))
    let outcome = try await drafter(calls, writer).run(cancel: CancelToken())
    #expect(outcome == .unavailable("Apple Intelligence is turned off in Settings."))
    #expect(calls.asked == 0)
    #expect(calls.sent.isEmpty)
  }

  @Test func aDraftIsSentWithTheRevisionOfTheRequestItAnswers() async throws {
    let calls = FakeTitleCalls([request("m1")])
    let outcome = try await drafter(calls, FakeTitleWriter()).run(cancel: CancelToken())
    #expect(outcome == .drafted(asked: 1, sent: 1, stored: 1))
    #expect(calls.sent.first?.first?.memoryId == "m1")
    #expect(calls.sent.first?.first?.factsRevision == 3)
  }

  @Test func aDraftLongerThanEightyCharactersIsNeverSent() async throws {
    let calls = FakeTitleCalls([request("m1")])
    let writer = FakeTitleWriter(lines: ["trip": String(repeating: "a", count: 81)])
    let outcome = try await drafter(calls, writer).run(cancel: CancelToken())
    #expect(outcome == .drafted(asked: 1, sent: 0, stored: 0))
    #expect(calls.sent.isEmpty)
  }

  @Test func aLineOfExactlyEightyCharactersIsKept() {
    #expect(TitleLine.clean(String(repeating: "a", count: 80)) != nil)
    #expect(TitleLine.clean(String(repeating: "a", count: 81)) == nil)
  }

  @Test func aDraftIsOneLineWithoutQuotationMarks() {
    #expect(TitleLine.clean("\"Three days in Lisbon\"\nand more") == "Three days in Lisbon")
    #expect(TitleLine.clean("   \n  ") == nil)
  }
}
