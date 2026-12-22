import SwiftUI

extension View {
  /// Why a sign-out did not happen, with the way out that asks nothing of the server.
  func signOutFailedAlert(_ model: AppModel) -> some View {
    alert(
      "Could not sign out",
      isPresented: Binding(get: { model.signOutIssue != nil }, set: { if !$0 { model.signOutIssue = nil } })
    ) {
      Button("Sign out anyway", role: .destructive) { Task { await model.signOut(force: true) } }
      Button("Stay signed in", role: .cancel) { model.signOutIssue = nil }
    } message: {
      Text(verbatim: model.signOutMessage ?? "")
    }
  }

  /// While the app leaves a library or signs out: says so and takes no taps.
  func leavingProgress(_ leaving: AppModel.Leaving?) -> some View {
    disabled(leaving != nil)
      .overlay {
        if let leaving {
          ProgressView {
            leaving == .signingOut ? Text("Signing out") : Text("Leaving the library")
          }
          .padding()
          .background(.regularMaterial, in: .rect(cornerRadius: 12))
          .accessibilityIdentifier("leaving.progress")
        }
      }
  }
}
