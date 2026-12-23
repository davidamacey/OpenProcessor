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
        .modifier(SpinnerStillness(still: model.environment.stub?.stillSpinners == true))
    }
  }
}
