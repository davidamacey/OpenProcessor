import Testing

@testable import Cropwright

/// Why the status card says the backup is not sending, from the path and the switches alone.
@Suite struct BackupReasonTests {
  private let wifi = PathSnapshot(satisfied: true, constrained: false, expensive: false)
  private let cellular = PathSnapshot(satisfied: true, constrained: false, expensive: true)
  private let offline = PathSnapshot(satisfied: false, constrained: false, expensive: false)
  private let lowData = PathSnapshot(satisfied: true, constrained: true, expensive: false)

  private func reason(
    _ path: PathSnapshot, wifiOnly: Bool = true, cellularOn: Bool = false, paused: Bool = false,
    running: Bool = false, waiting: UInt64 = 5
  ) -> BackupReason? {
    let (defaults, suite) = makeDefaults()
    defer { defaults.removePersistentDomain(forName: suite) }
    defaults.set(wifiOnly, forKey: DeviceSettings.Key.wifiOnly)
    defaults.set(cellularOn, forKey: DeviceSettings.Key.cellular)
    return BackupReason.of(
      paused: paused, running: running, waiting: waiting, path: path,
      policy: NetworkPolicy(settings: DeviceSettings(defaults: defaults)))
  }

  @Test func pausedComesFirst() {
    #expect(reason(offline, paused: true) == .paused)
    #expect(reason(wifi, paused: true, waiting: 0) == .paused)
  }

  @Test func theNetworkSaysWhyNothingIsSent() {
    #expect(reason(offline) == .noNetwork)
    #expect(reason(lowData) == .lowDataMode)
    #expect(reason(cellular) == .waitingForWiFi, "Wi-Fi only is on")
    #expect(reason(cellular, wifiOnly: false, cellularOn: false) == .cellularOff)
    #expect(reason(cellular, wifiOnly: false, cellularOn: true) == .waitingForSystem, "allowed: iOS decides when")
    #expect(reason(wifi) == .waitingForSystem)
  }

  @Test func nothingToSayWhileRunningOrWhenNothingWaits() {
    #expect(reason(wifi, running: true) == nil)
    #expect(reason(offline, waiting: 0) == nil)
  }

  @Test func eachReasonHasWordsAndASymbol() {
    #expect(BackupReason.paused.words == "Paused")
    #expect(BackupReason.waitingForWiFi.words == "Waiting for Wi-Fi")
    #expect(BackupReason.noNetwork.words == "No network")
    #expect(BackupReason.cellularOff.words == "Cellular data is off")
    #expect(BackupReason.waitingForSystem.words == "Waiting for iOS to run backup")
  }
}
