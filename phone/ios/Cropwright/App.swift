import SwiftUI

@main
struct CropwrightApp: App {
  @UIApplicationDelegateAdaptor(AppDelegate.self) private var appDelegate
  @State private var model = AppModel(environment: .live())

  var body: some Scene {
    WindowGroup {
      RootView()
        .environment(model)
        .preferredColorScheme(.dark)
        .modifier(StillScreen(still: model.environment.stub?.still == true))
    }
  }
}
