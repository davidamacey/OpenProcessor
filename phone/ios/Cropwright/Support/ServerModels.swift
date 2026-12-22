import Foundation

/// One way to sign in, as the server offers it (`AuthMethodOffer` in `contracts/openapi/curation.json`).
struct SignInMethod: Decodable, Equatable {
  let label: String?
  let offered: Bool?
  let reason: String?

  enum CodingKeys: String, CodingKey, CaseIterable {
    case label
    case offered
    case reason
  }
}

/// `GET /curation/auth/status` (public): what the server offers at sign-in. Only the fields the
/// connect screen shows are read; any other field is ignored, so a server that adds one still decodes.
struct AuthStatus: Decodable, Equatable {
  let setupNeeded: Bool?
  /// While the server is still to be set up: its own sentence naming what to run there.
  let setupMessage: String?
  let methods: [SignInMethod]

  enum CodingKeys: String, CodingKey, CaseIterable {
    case setupNeeded = "setup_required"
    case setupMessage = "setup_message"
    case methods
  }

  init(setupNeeded: Bool?, setupMessage: String? = nil, methods: [SignInMethod]) {
    self.setupNeeded = setupNeeded
    self.setupMessage = setupMessage
    self.methods = methods
  }

  init(from decoder: Decoder) throws {
    let values = try decoder.container(keyedBy: CodingKeys.self)
    setupNeeded = try values.decodeIfPresent(Bool.self, forKey: .setupNeeded)
    setupMessage = try values.decodeIfPresent(String.self, forKey: .setupMessage)
    methods = try values.decodeIfPresent([SignInMethod].self, forKey: .methods) ?? []
  }

  /// Whether a person can sign in here now.
  var offersSignIn: Bool {
    setupNeeded != true && (methods.isEmpty || methods.contains { $0.offered != false })
  }

  /// What to show under the offer: the setup sentence while the server is still to be set up, else the served
  /// names of the methods on offer and the served reasons of those that are not.
  var offerLines: [String] {
    if setupNeeded == true, let setupMessage { return [setupMessage] }
    return methods.compactMap { method in
      guard let label = method.label else { return nil }
      if method.offered == false, let reason = method.reason { return "\(label): \(reason)" }
      return label
    }
  }
}

/// One library of the person: a project of kind `library` he owns (`ProjectSummary` in
/// `contracts/openapi/curation.json`).
struct Library: Decodable, Equatable, Identifiable {
  let slug: String
  let displayName: String
  let kind: String
  let writable: Bool
  let selectable: Bool

  var id: String { slug }

  enum CodingKeys: String, CodingKey, CaseIterable {
    case slug
    case displayName = "display_name"
    case kind
    case writable
    case selectable
  }
}

/// A page of `GET /curation/projects`.
struct LibraryPage: Decodable {
  let projects: [Library]
  let nextCursor: String?

  enum CodingKeys: String, CodingKey, CaseIterable {
    case projects
    case nextCursor = "next_cursor"
  }

  /// The libraries a phone can back up into: owned (writable) and openable.
  var backupTargets: [Library] {
    projects.filter { $0.kind == "library" && $0.writable && $0.selectable }
  }
}
