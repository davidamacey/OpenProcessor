import OPPhoneCore
import SwiftUI

/// Server address (typed or scanned), then the server's own sign-in page in the system browser, or, for a code
/// made on a signed-in computer, a confirm step and the wait for that computer's approval.
struct ConnectView: View {
  @Environment(AppModel.self) private var model
  @State private var scanning = false
  @FocusState private var focused: Bool

  var body: some View {
    @Bindable var model = model
    Form {
      Section {
        TextField("Server address", text: $model.address)
          .keyboardType(.URL)
          .textContentType(.URL)
          .textInputAutocapitalization(.never)
          .autocorrectionDisabled()
          .submitLabel(.go)
          .focused($focused)
          .onSubmit { Task { await model.checkServer() } }
          .accessibilityLabel("Server address")
          .accessibilityIdentifier("connect.address")
        Button("Scan QR code", systemImage: "qrcode.viewfinder") { scanning = true }
          .accessibilityIdentifier("connect.scan")
      } header: {
        Text("Your server")
      } footer: {
        Text("The address and QR code are on your server's Phones page.")
      }

      Section { statusRows }

      if showsCheckButton {
        Section {
          Button("Check server", systemImage: "network") {
            focused = false
            Task { await model.checkServer() }
          }
          .accessibilityIdentifier("connect.check")
        }
      }
    }
    .navigationTitle("Connect")
    .sheet(isPresented: $scanning) {
      QRScannerSheet { text in
        scanning = false
        Task { await model.useScanned(text) }
      }
    }
  }

  /// The check button is for the steps before the server has answered; the sign-in button replaces it.
  private var showsCheckButton: Bool {
    switch model.connect {
    case .empty, .failed: return true
    case .checking, .offered, .signingIn, .confirm, .awaitingApproval: return false
    }
  }

  @ViewBuilder
  private var statusRows: some View {
    switch model.connect {
    case .empty:
      Label("Enter your server's address, then check it.", systemImage: "info.circle")
        .accessibilityIdentifier("connect.empty")
    case .checking:
      HStack {
        ProgressView()
        Text("Checking the server")
      }
      .accessibilityElement(children: .combine)
      .accessibilityIdentifier("connect.checking")
    case .failed(let sentence):
      VStack(alignment: .leading, spacing: 8) {
        Text(verbatim: sentence)
          .foregroundStyle(.red)
          .accessibilityIdentifier("connect.error")
        Button("Try again", systemImage: "arrow.clockwise") { Task { await model.checkServer() } }
          .accessibilityIdentifier("connect.retry")
      }
    case .offered(let status):
      VStack(alignment: .leading, spacing: 8) {
        Label("This server is ready for you.", systemImage: "checkmark.circle")
          .accessibilityIdentifier("connect.ready")
        ForEach(status.offerLines, id: \.self) { line in
          Text(verbatim: line).font(.footnote).foregroundStyle(.secondary)
        }
      }
      Button("Sign in", systemImage: "person.badge.key") { Task { await model.signIn() } }
        .accessibilityIdentifier("connect.signin")
    case .signingIn:
      HStack {
        ProgressView()
        Text("Waiting for you to sign in")
      }
      .accessibilityElement(children: .combine)
      .accessibilityIdentifier("connect.signingin")
    case .confirm(let preview):
      confirmRows(preview)
    case .awaitingApproval(let preview):
      awaitingRows(preview)
    }
  }

  @ViewBuilder
  private func confirmRows(_ preview: PairingPreview) -> some View {
    VStack(alignment: .leading, spacing: 8) {
      Text("Join \(preview.library) as \(preview.account)?")
        .font(.headline)
        .accessibilityAddTraits(.isHeader)
        .accessibilityIdentifier("connect.confirm")
      Text("Your computer will show this iPhone's name and ask you to approve it.")
        .font(.footnote)
        .foregroundStyle(.secondary)
    }
    Button("Join", systemImage: "person.crop.circle.badge.checkmark") { Task { await model.joinPairing() } }
      .accessibilityIdentifier("connect.join")
    Button("Sign in instead", systemImage: "person.badge.key") { Task { await model.signInInstead() } }
      .accessibilityIdentifier("connect.signin.instead")
    Button("Cancel", role: .cancel) { model.cancelPairing() }
      .accessibilityIdentifier("connect.cancel")
  }

  @ViewBuilder
  private func awaitingRows(_ preview: PairingPreview) -> some View {
    VStack(alignment: .leading, spacing: 8) {
      HStack {
        ProgressView()
        Text("Waiting for approval on your computer")
      }
      .accessibilityElement(children: .combine)
      .accessibilityIdentifier("connect.awaiting")
      Text("Approve this iPhone for \(preview.library) on the screen that showed the code.")
        .font(.footnote)
        .foregroundStyle(.secondary)
    }
    Button("Cancel", role: .cancel) { model.cancelPairing() }
      .accessibilityIdentifier("connect.awaiting.cancel")
  }
}
