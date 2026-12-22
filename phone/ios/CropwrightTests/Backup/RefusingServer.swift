import Foundation
import Network
import Synchronization
import Testing

/// A server on the loopback address that answers every request as a server answers a revoked key, and keeps the
/// request lines it was sent.
final class RefusingServer: Sendable {
  private let listener: NWListener
  private let lines: RequestLines
  private let held: HeldConnections
  let address: String

  private init(listener: NWListener, lines: RequestLines, held: HeldConnections, port: UInt16) {
    self.listener = listener
    self.lines = lines
    self.held = held
    address = "http://127.0.0.1:\(port)"
  }

  var requests: [String] { lines.all }

  /// With `answers` false it reads each request and never answers it.
  static func start(answers: Bool = true) async throws -> RefusingServer {
    let listener = try NWListener(using: .tcp, on: .any)
    let body = #"{"detail":{"error":"credential_refused","message":"This key was revoked."}}"#
    let head = "HTTP/1.1 401 Unauthorized\r\nContent-Type: application/json\r\n"
    let answer = Data((head + "Content-Length: \(body.utf8.count)\r\nConnection: close\r\n\r\n" + body).utf8)
    let lines = RequestLines()
    let held = HeldConnections()
    listener.newConnectionHandler = { connection in
      connection.start(queue: .global())
      connection.receive(minimumIncompleteLength: 1, maximumLength: 65_536) { data, _, _, _ in
        lines.add(String(bytes: (data ?? Data()).prefix { $0 != 13 }, encoding: .utf8) ?? "")
        guard answers else { return held.add(connection) }
        connection.send(content: answer, completion: .contentProcessed { _ in connection.cancel() })
      }
    }
    let ready = AsyncStream<UInt16> { continuation in
      listener.stateUpdateHandler = { state in
        if case .ready = state, let port = listener.port?.rawValue {
          continuation.yield(port)
          continuation.finish()
        }
        if case .failed = state { continuation.finish() }
      }
    }
    listener.start(queue: .global())
    var port: UInt16?
    for await found in ready { port = found }
    return RefusingServer(listener: listener, lines: lines, held: held, port: try #require(port))
  }

  func stop() {
    listener.cancel()
    held.closeAll()
  }
}

/// The connections a silent server keeps open until it stops.
final class HeldConnections: Sendable {
  private let value = Mutex<[NWConnection]>([])

  func add(_ connection: NWConnection) { value.withLock { $0.append(connection) } }

  func closeAll() {
    for connection in value.withLock({ $0 }) { connection.cancel() }
  }
}

/// The first line of each request, in order.
final class RequestLines: Sendable {
  private let value = Mutex<[String]>([])

  var all: [String] { value.withLock { $0 } }

  func add(_ line: String) { value.withLock { $0.append(line) } }
}
