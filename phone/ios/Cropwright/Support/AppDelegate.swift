import UIKit

/// The system calls SwiftUI has no scene hook for: the background upload session's events, which can
/// relaunch the app with no screen.
/// https://developer.apple.com/documentation/uikit/uiapplicationdelegate/application(_:handleeventsforbackgroundurlsession:completionhandler:)
final class AppDelegate: NSObject, UIApplicationDelegate {
  func application(
    _ application: UIApplication, handleEventsForBackgroundURLSession identifier: String,
    completionHandler: @escaping () -> Void
  ) {
    BackupCenter.shared.backgroundEvents(identifier: identifier, completion: completionHandler)
  }
}
