import SwiftUI

/// The app's tabs: Photos, Albums, Backup and Settings.
struct MainTabs: View {
  var body: some View {
    LibraryScope {
      TabView {
        NavigationStack { TimelineScreen() }
          .tabItem { Label("Photos", systemImage: "photo.on.rectangle") }

        NavigationStack { AlbumsScreen() }
          .tabItem { Label("Albums", systemImage: "rectangle.stack") }

        NavigationStack {
          if let controller = BackupCenter.shared.controller { BackupScreen(controller: controller) }
        }
        .tabItem { Label("Backup", systemImage: "icloud.and.arrow.up") }

        NavigationStack { SettingsView() }
          .tabItem { Label("Settings", systemImage: "gearshape") }
      }
    }
  }
}
