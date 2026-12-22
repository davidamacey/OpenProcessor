import Foundation
@preconcurrency import OPPhoneCore

/// The words of the backup's stats, read from the core's local queue.
enum BackupWords {
  /// What is left of the backup `status` counts; nil while it lists nothing, when "Everything is backed up" would be
  /// said of photos that were never looked at.
  static func left(_ left: WaitingTotals, of status: BackupStatus) -> String? {
    status.isEmpty ? nil : self.left(count: left.count, bytes: left.bytes, unsized: left.unsizedCount)
  }

  /// The words of an empty queue; `status` lists nothing until the photos were looked at.
  static func emptyQueue(of status: BackupStatus?) -> String {
    guard status?.isEmpty == false else { return String(localized: "Nothing to back up yet") }
    return String(localized: "Everything is backed up")
  }

  /// "1,240 photos and videos, 18.4 GB left to back up". Sizes the platform has not given yet (PhotoKit gives
  /// none before a resource is read) make the figure "at least".
  static func left(count: UInt64, bytes: UInt64, unsized: UInt64) -> String {
    guard count > 0 else { return String(localized: "Everything is backed up") }
    let number = count.formatted(.number)
    guard bytes > 0 else { return String(localized: "\(number) photos and videos left to back up") }
    let size = ByteCountFormatter.string(fromByteCount: Int64(clamping: bytes), countStyle: .file)
    if unsized > 0 {
      return String(localized: "\(number) photos and videos, at least \(size) left to back up")
    }
    return String(localized: "\(number) photos and videos, \(size) left to back up")
  }

  /// "12 on the server, processing": files the server holds safely and has not finished with.
  static func onServer(count: UInt64) -> String {
    String(localized: "\(count.formatted(.number)) on the server, processing")
  }

  static func size(_ bytes: UInt64?) -> String {
    guard let bytes else { return String(localized: "Size not known yet") }
    return ByteCountFormatter.string(fromByteCount: Int64(clamping: bytes), countStyle: .file)
  }
}
