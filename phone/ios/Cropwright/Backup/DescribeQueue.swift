import Foundation
import Synchronization

/// The assets whose files the server accepted or that changed, and whose description waits to be sent. A file
/// beside the core's store: the upload session adds to it on its own queue, a pass reads and drains it.
final class DescribeQueue: Sendable {
  let file: URL
  private let lock = Mutex(())

  init(folder: URL) {
    file = folder.appendingPathComponent("describe_pending", isDirectory: false)
  }

  func add(_ localRef: String) {
    lock.withLock { _ in
      var refs = read()
      if refs.insert(localRef).inserted { write(refs) }
    }
  }

  /// Puts these assets back: a description the server could not take yet waits for the next pass.
  func add(contentsOf localRefs: [String]) {
    lock.withLock { _ in write(read().union(localRefs)) }
  }

  func pending() -> Set<String> {
    lock.withLock { _ in read() }
  }

  func remove(_ localRefs: [String]) {
    lock.withLock { _ in write(read().subtracting(localRefs)) }
  }

  private func read() -> Set<String> {
    guard let text = try? String(contentsOf: file, encoding: .utf8) else { return [] }
    return Set(text.split(separator: "\n").map(String.init))
  }

  private func write(_ refs: Set<String>) {
    try? refs.sorted().joined(separator: "\n").write(to: file, atomically: true, encoding: .utf8)
  }
}
