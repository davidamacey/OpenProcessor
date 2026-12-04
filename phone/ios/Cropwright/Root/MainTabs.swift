import SwiftUI

/// The navigation every later lane fills: Photos, Albums, Backup and Settings.
struct MainTabs: View {
  var body: some View {
    LibraryScope {
      TabView {
        NavigationStack { TimelineScreen() }
          .tabItem { Label("Photos", systemImage: "photo.on.rectangle") }

        NavigationStack { AlbumsScreen() }
          .tabItem { Label("Albums", systemImage: "rectangle.stack") }

        NavigationStack {
          if let controller = BackupCenter.shared.controller {
            BackupScreen(controller: controller)
          } else {
            PlaceholderScreen(
              title: "Backup", symbol: "icloud.and.arrow.up",
              message: "Back up this iPhone's photos here once backup is switched on.")
          }
        }
        .tabItem { Label("Backup", systemImage: "icloud.and.arrow.up") }

        NavigationStack { SettingsView() }
          .tabItem { Label("Settings", systemImage: "gearshape") }
      }
    }
  }
}

/// A tab no lane has filled yet: its title and one sentence of what will be there.
struct PlaceholderScreen: View {
  let title: LocalizedStringKey
  let symbol: String
  let message: LocalizedStringKey

  var body: some View {
    ContentUnavailableView {
      Label(title, systemImage: symbol)
    } description: {
      Text(message)
    }
    .navigationTitle(title)
  }
}
