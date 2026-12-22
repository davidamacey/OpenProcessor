import Foundation
import Testing

@testable import Cropwright

@Suite struct ServerModelsTests {
  private func decode<T: Decodable>(_ type: T.Type, _ json: String) throws -> T {
    try HTTPServerDirectory.decode(type, from: Data(json.utf8))
  }

  @Test func authStatusWithAnUnknownFieldStillDecodes() throws {
    let status = try decode(
      AuthStatus.self,
      """
      {"setup_required": false, "methods": [{"label": "Password", "offered": true, "kind": "password", "extra": 1}],
       "provider_button": "Sign in with Acme", "a_field_from_the_future": {"x": 1}}
      """)
    #expect(status.offersSignIn)
    #expect(status.offerLines == ["Password"])
  }

  @Test func serverStillToBeSetUpOffersNoSignInAndSaysWhatToRun() throws {
    let status = try decode(
      AuthStatus.self,
      """
      {"setup_required": true, "setup_message": "Run the setup command on the server.",
       "methods": [{"label": "Password", "offered": true}]}
      """)
    #expect(!status.offersSignIn)
    #expect(status.offerLines == ["Run the setup command on the server."])
  }

  /// A name the app reads that the server does not send decodes as nothing and is silently wrong on a person's
  /// phone, so every name is looked up in the generated contract.
  @Test func everyWireNameTheAppReadsIsInTheServersContract() throws {
    var contract = URL(filePath: #filePath)
    for _ in 0..<4 { contract.deleteLastPathComponent() }  // the file, then CropwrightTests, ios and phone
    contract.append(path: "contracts/openapi/curation.json")
    let root = try #require(
      JSONSerialization.jsonObject(with: Data(contentsOf: contract)) as? [String: Any])
    let schemas = try #require((root["components"] as? [String: Any])?["schemas"] as? [String: Any])
    func served(_ model: String) throws -> Set<String> {
      let schema = try #require(schemas[model] as? [String: Any], "no \(model) in the contract")
      return Set(try #require(schema["properties"] as? [String: Any]).keys)
    }
    let read: [(String, [String])] = [
      ("AuthStatus", AuthStatus.CodingKeys.allCases.map(\.rawValue)),
      ("AuthMethodOffer", SignInMethod.CodingKeys.allCases.map(\.rawValue)),
      ("ProjectSummary", Library.CodingKeys.allCases.map(\.rawValue)),
      ("ProjectsResponse", LibraryPage.CodingKeys.allCases.map(\.rawValue)),
    ]
    for (model, names) in read {
      let missing = try Set(names).subtracting(served(model))
      #expect(missing.isEmpty, "\(model) does not serve \(missing.sorted())")
    }
  }

  @Test func methodsAllOffByTheServerOfferNoSignInAndShowTheirReasons() throws {
    let status = try decode(
      AuthStatus.self, #"{"methods": [{"label": "Passkey", "offered": false, "reason": "Needs HTTPS"}]}"#)
    #expect(!status.offersSignIn)
    #expect(status.offerLines == ["Passkey: Needs HTTPS"])
  }

  @Test func onlyOwnedLibrariesAreBackupTargets() throws {
    let page = try decode(
      LibraryPage.self,
      """
      {"projects": [
        {"slug": "family", "display_name": "Family", "kind": "library", "writable": true, "selectable": true, "x": 1},
        {"slug": "shared", "display_name": "Shared", "kind": "library", "writable": false, "selectable": true},
        {"slug": "work", "display_name": "Work", "kind": "workspace", "writable": true, "selectable": true},
        {"slug": "busy", "display_name": "Busy", "kind": "library", "writable": true, "selectable": false}],
       "next_cursor": null, "total": 4}
      """)
    #expect(page.backupTargets.map(\.slug) == ["family"])
    #expect(page.nextCursor == nil)
  }

  @Test func answerThatIsNotTheContractIsAFailureNotACrash() {
    #expect(throws: (any Error).self) { try decode(LibraryPage.self, #"{"nothing": 1}"#) }
  }

  @Test func refusalCarriesTheServedSentence() {
    let body = Data(#"{"detail": {"error": "credential_refused", "message": "The key was revoked."}}"#.utf8)
    guard case .Refused(let status, let code, let message) = HTTPServerDirectory.refusal(status: 401, body: body)
    else {
      Issue.record("not a refusal")
      return
    }
    #expect(status == 401)
    #expect(code == "credential_refused")
    #expect(message == "The key was revoked.")
  }

  @Test func refusalWithoutABodyStillSaysSomething() {
    guard case .Refused(_, _, let message) = HTTPServerDirectory.refusal(status: 404, body: Data()) else {
      Issue.record("not a refusal")
      return
    }
    #expect(!message.isEmpty)
  }
}
