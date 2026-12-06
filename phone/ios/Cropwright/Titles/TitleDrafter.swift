import Foundation
import OPPhoneCore

#if canImport(FoundationModels)
  import FoundationModels
#endif

/// The title calls of the core, as the drafter uses them.
protocol TitleCalls: Sendable {
  func requests(cancel: CancelToken) async throws -> [TitleRequest]
  func sendDrafts(drafts: [TitleDraft], cancel: CancelToken) async throws -> TitleDraftResult
}

extension Titles: TitleCalls {}

/// Whether this iPhone can write a title, and if not, why in words.
enum TitleAbility: Equatable {
  case ready
  case unavailable(String)
}

/// Writes one line from the facts of a memory.
protocol TitleWriting: Sendable {
  var ability: TitleAbility { get }
  func write(_ facts: TitleFacts) async throws -> String
}

/// What a draft must be before it is sent: one line of at most 80 characters (the server's rule, counted the way
/// the core counts, in Unicode scalars). A line that is too long is dropped, never cut, so no title ends in the
/// middle of a word.
enum TitleLine {
  static let longest = 80

  static func clean(_ text: String) -> String? {
    let quotes = CharacterSet(charactersIn: "\"'\u{201C}\u{201D}\u{2018}\u{2019}")
    let first = text.split(whereSeparator: \.isNewline).first.map(String.init) ?? ""
    let line = first.trimmingCharacters(in: .whitespaces.union(quotes))
    guard !line.isEmpty, line.unicodeScalars.count <= longest else { return nil }
    return line
  }
}

/// Drafts a title for each memory the server asks about, when the person turned drafting on, the server's
/// configuration says it takes drafts and this iPhone can write them. Nothing the phone writes is a title: the server offers the draft and the
/// person uses it or not.
struct TitleDrafter: Sendable {
  enum Outcome: Equatable {
    /// The person has not turned drafting on: nothing was asked of the server or the model.
    case off
    /// The server's configuration says it takes no drafts: nothing was asked of it or the model.
    case serverOff
    /// This iPhone cannot write titles: nothing was asked of the server.
    case unavailable(String)
    /// The server asked for `asked` memories; `sent` drafts went back and the server kept `stored`.
    case drafted(asked: Int, sent: Int, stored: UInt32)
  }

  let calls: any TitleCalls
  let writer: any TitleWriting
  let isOn: @Sendable () -> Bool
  /// `PhoneConfig.titleDrafts`: whether the server takes drafts at all.
  let serverTakes: Bool

  func run(cancel: CancelToken) async throws -> Outcome {
    guard isOn() else { return .off }
    guard serverTakes else { return .serverOff }
    if case .unavailable(let why) = writer.ability { return .unavailable(why) }
    let requests = try await calls.requests(cancel: cancel)
    var drafts: [TitleDraft] = []
    for request in requests {
      try Task.checkCancellation()
      guard let text = try? await writer.write(request.facts), let line = TitleLine.clean(text) else { continue }
      drafts.append(TitleDraft(memoryId: request.memoryId, factsRevision: request.factsRevision, draft: line))
    }
    guard !drafts.isEmpty else { return .drafted(asked: requests.count, sent: 0, stored: 0) }
    let answer = try await calls.sendDrafts(drafts: drafts, cancel: cancel)
    return .drafted(asked: requests.count, sent: drafts.count, stored: answer.stored)
  }
}

/// Apple's on-device language model (iOS 26 and later, Apple Intelligence). The prompt holds only the facts the
/// server served as words; the model sees no picture and no face.
/// https://developer.apple.com/documentation/foundationmodels
enum TitleModel {
  static func current(arguments: [String] = ProcessInfo.processInfo.arguments) -> any TitleWriting {
    if let stub = StubTitleWriter(arguments: arguments) { return stub }
    #if canImport(FoundationModels)
      if #available(iOS 26, *) { return SystemTitleWriter() }
    #endif
    return UnavailableTitleWriter(why: String(localized: "Title drafts need iOS 26 or later."))
  }
}

struct UnavailableTitleWriter: TitleWriting {
  let why: String
  var ability: TitleAbility { .unavailable(why) }

  func write(_ facts: TitleFacts) async throws -> String { throw CancellationError() }
}

/// Stub mode with `-stub-title-model ready|not_eligible|not_enabled|not_ready`: the switch can be seen in each state.
struct StubTitleWriter: TitleWriting {
  let ability: TitleAbility

  init?(arguments: [String]) {
    guard StubLaunch(arguments: arguments) != nil,
      let word = StubLaunch.value(of: "-stub-title-model", in: arguments)
    else { return nil }
    switch word {
    case "not_eligible": ability = .unavailable(TitleWords.notEligible)
    case "not_enabled": ability = .unavailable(TitleWords.notEnabled)
    case "not_ready": ability = .unavailable(TitleWords.notReady)
    default: ability = .ready
    }
  }

  func write(_ facts: TitleFacts) async throws -> String { facts.kind }
}

enum TitleWords {
  static var notEligible: String { String(localized: "This iPhone cannot run Apple's on-device model.") }
  static var notEnabled: String { String(localized: "Apple Intelligence is turned off in Settings.") }
  static var notReady: String { String(localized: "Apple's on-device model is still getting ready.") }
}

#if canImport(FoundationModels)
  @available(iOS 26, *)
  @Generable
  struct DraftedTitle {
    @Guide(description: "One short line, at most 80 characters, with no quotation marks")
    var title: String
  }

  @available(iOS 26, *)
  struct SystemTitleWriter: TitleWriting {
    var ability: TitleAbility {
      switch SystemLanguageModel.default.availability {
      case .available: return .ready
      case .unavailable(.deviceNotEligible): return .unavailable(TitleWords.notEligible)
      case .unavailable(.appleIntelligenceNotEnabled): return .unavailable(TitleWords.notEnabled)
      case .unavailable: return .unavailable(TitleWords.notReady)
      }
    }

    func write(_ facts: TitleFacts) async throws -> String {
      let session = LanguageModelSession(
        instructions: "You write a short title for a photo memory from the facts given. Use only those facts.")
      let answer = try await session.respond(to: Self.prompt(facts), generating: DraftedTitle.self)
      return answer.content.title
    }

    static func prompt(_ facts: TitleFacts) -> String {
      var lines = ["Kind of memory: \(facts.kind)", "When: \(facts.period)"]
      if !facts.places.isEmpty { lines.append("Places: " + facts.places.joined(separator: ", ")) }
      if !facts.people.isEmpty { lines.append("People: " + facts.people.joined(separator: ", ")) }
      if let season = facts.season { lines.append("Season: \(season)") }
      if !facts.events.isEmpty { lines.append("Events: " + facts.events.joined(separator: ", ")) }
      return lines.joined(separator: "\n")
    }
  }
#endif
