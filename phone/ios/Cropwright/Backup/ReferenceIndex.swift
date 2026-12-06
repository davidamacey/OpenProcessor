import Foundation

/// Which PhotoKit identifier a reference of the core stands for. The core keeps only the reference (the SHA-256 of
/// the identifier), so a screen that needs the asset itself looks the identifier up here. The map of the whole
/// library is built on the first question and again after a miss that is not fresh, so a photo added since is found
/// without making a map for every question.
protocol ReferenceResolving: Sendable {
  func identifier(for localRef: String) async -> String?
}

actor ReferenceIndex: ReferenceResolving {
  private let scanner: LibraryScanner
  private let freshFor: TimeInterval
  private var known: [String: String] = [:]
  private var builtAt: Date?

  init(scanner: LibraryScanner, freshFor: TimeInterval = 30) {
    self.scanner = scanner
    self.freshFor = freshFor
  }

  func identifier(for localRef: String) async -> String? {
    if let found = known[localRef] { return found }
    if let builtAt, Date().timeIntervalSince(builtAt) < freshFor { return nil }
    known = await scanner.allReferences()
    builtAt = Date()
    return known[localRef]
  }
}
