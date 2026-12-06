import SwiftUI

/// What the person sets for this iPhone, the way out, and what this app is.
struct SettingsView: View {
  @Environment(AppModel.self) private var model
  // periphery:ignore - read through its projected value (`$confirmingSignOut`), which the index does not count
  @State private var confirmingSignOut = false
  // periphery:ignore - read through its projected value (`$confirmingChange`), which the index does not count
  @State private var confirmingChange = false

  var body: some View {
    SettingsForm(model: model, confirmingSignOut: $confirmingSignOut, confirmingChange: $confirmingChange)
      .navigationTitle("Settings")
      .confirmationDialog(
        "Sign out of this library?", isPresented: $confirmingSignOut, titleVisibility: .visible
      ) {
        Button("Sign out", role: .destructive) { Task { await model.signOut() } }
        Button("Cancel", role: .cancel) {}
      } message: {
        Text("This iPhone is removed from the library's Phones page. Photos on this iPhone and in the library stay.")
      }
      .confirmationDialog(
        "Change library?", isPresented: $confirmingChange, titleVisibility: .visible
      ) {
        Button("Change library", role: .destructive) { Task { await model.changeLibrary() } }
          .accessibilityIdentifier("settings.changelibrary.confirm")
        Button("Cancel", role: .cancel) {}
      } message: {
        Text(
          """
          The new library gets its own backup. Photos already backed up stay in this library, \
          and the waiting list for this library on this iPhone is cleared.
          """)
      }
      .alert(
        "Could not change library",
        isPresented: Binding(
          get: { model.changeLibraryIssue != nil }, set: { if !$0 { model.changeLibraryIssue = nil } })
      ) {
        Button("OK", role: .cancel) { model.changeLibraryIssue = nil }
      } message: {
        Text(verbatim: model.changeLibraryIssue ?? "")
      }
      .alert(
        "Could not sign out",
        isPresented: Binding(get: { model.signOutIssue != nil }, set: { if !$0 { model.signOutIssue = nil } })
      ) {
        Button("Sign out anyway", role: .destructive) { Task { await model.signOut(force: true) } }
        Button("Stay signed in", role: .cancel) { model.signOutIssue = nil }
      } message: {
        Text(verbatim: model.signOutIssue ?? "")
      }
  }
}

/// The switches, each stored by `@AppStorage` in the app's defaults under its stable name.
private struct SettingsForm: View {
  let model: AppModel
  @Binding var confirmingSignOut: Bool
  @Binding var confirmingChange: Bool
  @AppStorage private var wifiOnly: Bool
  @AppStorage private var cellular: Bool
  @AppStorage private var icloudOriginals: Bool
  @AppStorage private var cacheGB: Int
  @AppStorage private var freeUpDays: Int
  @AppStorage private var deleteSyncUp: Bool
  @AppStorage private var deleteSyncDown: Bool

  init(model: AppModel, confirmingSignOut: Binding<Bool>, confirmingChange: Binding<Bool>) {
    self.model = model
    _confirmingSignOut = confirmingSignOut
    _confirmingChange = confirmingChange
    let defaults = model.environment.defaults
    typealias Key = DeviceSettings.Key
    typealias Initial = DeviceSettings.Default
    _wifiOnly = AppStorage(wrappedValue: Initial.wifiOnly, Key.wifiOnly, store: defaults)
    _cellular = AppStorage(wrappedValue: Initial.cellular, Key.cellular, store: defaults)
    _icloudOriginals = AppStorage(wrappedValue: Initial.icloudOriginals, Key.icloudOriginals, store: defaults)
    _cacheGB = AppStorage(wrappedValue: Initial.cacheGB, Key.cacheGB, store: defaults)
    _freeUpDays = AppStorage(wrappedValue: Initial.freeUpDays, Key.freeUpDays, store: defaults)
    _deleteSyncUp = AppStorage(wrappedValue: Initial.deleteSyncUp, Key.deleteSyncUp, store: defaults)
    _deleteSyncDown = AppStorage(wrappedValue: Initial.deleteSyncDown, Key.deleteSyncDown, store: defaults)
  }

  var body: some View {
    Form {
      Section {
        Toggle("Wi-Fi only", isOn: $wifiOnly)
          .accessibilityIdentifier("settings.wifi")
        Toggle("Allow cellular data", isOn: $cellular)
          .disabled(wifiOnly)
          .accessibilityIdentifier("settings.cellular")
        Toggle("Download originals from iCloud", isOn: $icloudOriginals)
          .accessibilityIdentifier("settings.icloud")
        if let controller = BackupCenter.shared.controller { PauseBackupToggle(controller: controller) }
      } header: {
        Text("Backup")
      } footer: {
        Text("Cellular data is used only when Wi-Fi only is off.")
      }

      Section {
        Picker("Picture cache", selection: $cacheGB) {
          ForEach(DeviceSettings.cacheChoices, id: \.self) { Text("\($0) GB").tag($0) }
        }
        .accessibilityIdentifier("settings.cache")
        .onChange(of: cacheGB) { model.cacheCapChanged() }
        Picker("Free up space after", selection: $freeUpDays) {
          ForEach(DeviceSettings.freeUpChoices, id: \.self) { Text("\($0) days").tag($0) }
        }
        .accessibilityIdentifier("settings.freeup")
        if let issue = model.cacheIssue {
          Text(verbatim: issue).foregroundStyle(.red)
        }
      } header: {
        Text("Storage on this iPhone")
      } footer: {
        Text("Backed-up photos older than this are offered for removal from this iPhone.")
      }

      Section {
        Toggle("Deleting here deletes in the library", isOn: $deleteSyncUp)
          .accessibilityIdentifier("settings.deleteup")
        Toggle("Deleting in the library offers deleting here", isOn: $deleteSyncDown)
          .accessibilityIdentifier("settings.deletedown")
      } header: {
        Text("Deleting")
      } footer: {
        Text("Both are off until you switch them on.")
      }

      TitleDraftSection(defaults: model.environment.defaults)

      Section {
        Button("Change library") { confirmingChange = true }
          .accessibilityIdentifier("settings.changelibrary")
      } footer: {
        Text("Back up this iPhone into another of your libraries. Your sign-in stays.")
      }

      Section {
        Button("Sign out", role: .destructive) { confirmingSignOut = true }
          .accessibilityIdentifier("settings.signout")
      }

      Section {
        LabeledContent("Version", value: model.environment.appVersion)
        LabeledContent("Server", value: model.serverText)
        LabeledContent("Library", value: model.libraryText)
        LabeledContent("This iPhone", value: String(model.deviceID.prefix(8)))
      } header: {
        Text("About")
      }
    }
  }
}

/// Pause backup, from Settings: the same switch as the Backup tab's button.
private struct PauseBackupToggle: View {
  let controller: BackupController

  var body: some View {
    Toggle(
      "Pause backup",
      isOn: Binding(
        get: { controller.isPaused },
        set: { paused in
          if paused {
            Task { await controller.pause() }
          } else {
            controller.resume()
            BackUpNow.start(controller)
          }
        })
    )
    .accessibilityIdentifier("settings.pause")
  }
}
