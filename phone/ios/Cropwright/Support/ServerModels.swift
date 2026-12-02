import Foundation

/// `GET /curation/auth/status` (public): what the server offers at sign-in. Only the fields the
/// connect screen shows are read; any other field is ignored, so a server that adds one still decodes.
struct AuthStatus: Decodable, Equatable {
  struct Method: Decodable, Equatable {
    let label: String?
    let offered: Bool?
    let reason: String?
  }

  let setupNeeded: Bool?
  let methods: [Method]

  enum CodingKeys: String, CodingKey {
    case setupNeeded = "setup_needed"
    case methods
  }

  init(setupNeeded: Bool?, methods: [Method]) {
    self.setupNeeded = setupNeeded
    self.methods = methods
  }

  init(from decoder: Decoder) throws {
    let values = try decoder.container(keyedBy: CodingKeys.self)
    setupNeeded = try values.decodeIfPresent(Bool.self, forKey: .setupNeeded)
    methods = try values.decodeIfPresent([Method].self, forKey: .methods) ?? []
  }

  /// Whether a person can sign in here now.
  var offersSignIn: Bool {
    setupNeeded != true && (methods.isEmpty || methods.contains { $0.offered != false })
  }

  /// The served names of the methods on offer, and the served reasons of those that are not.
  var offerLines: [String] {
    methods.compactMap { method in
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

  enum CodingKeys: String, CodingKey {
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

  enum CodingKeys: String, CodingKey {
    case projects
    case nextCursor = "next_cursor"
  }

  /// The libraries a phone can back up into: owned (writable) and openable.
  var backupTargets: [Library] {
    projects.filter { $0.kind == "library" && $0.writable && $0.selectable }
  }
}
