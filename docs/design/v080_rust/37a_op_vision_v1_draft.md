# Plan 37a: the `op.vision.v1alpha1` draft, line by line

> **Status:** draft, 25 Dec 2026, corrected after the independent review of that day (geometry read again in the
> code, package renamed to the alpha name). Side branch `int/engine-speed`. Not in a release, not in the frozen
> 0.8.0 scope. **Not compiled:** no protobuf compiler has read this text. The first step of card P0-1 in
> [plan 37](37_shared_service_phase0_cards.md) is to compile it and correct what the compiler refuses.
> It carries out section C of [plan 35](35_shared_engine_service_plan.md). Rules, error model, bounds and the
> differences from today's internal contract are in plan 37, sections B and C. This file holds only the text.

**Where this text goes.** `contracts/README.md` says every file under `contracts/` is generated and must not be
edited by hand, so a hand-written proto may not live there. Plan 35's working decision is that a proto lives with
the engine that serves it. Card P0-1 copies the block below, unchanged, to
`engine/crates/op_vision_proto/proto/op/vision/v1alpha1/vision.proto` (the folder matches the package, the file
name is snake case and is not the version: [AIP-191](https://google.aip.dev/191)). At the freeze the package
becomes `op.vision.v1` and the folder `v1` (plan 37, B1). After that copy this document is
reduced to a link to the file, in the same commit, so that there is one source.

**How to read the bounds.** `max N` in a comment is the hard ceiling of the contract: an engine refuses more
with `INVALID_ARGUMENT`. The live limit of an install is lower or equal and is stated in the capabilities
answer. A ceiling should not rise once the package is `v1` ([AIP-180](https://google.aip.dev/180) says to
avoid raising the upper bound of an input string; this contract applies it to every input). So the ceilings are
generous and the live limits are low.

```proto
// op.vision.v1alpha1: the task layer (layer 2) of the image and video engine.
//
// ALPHA: this package may change in breaking ways until it is frozen as op.vision.v1.
//
// Layer 1 (tensors) is the Open Inference Protocol service `inference.GRPCInferenceService`, served
// unchanged on the same port from its own proto file. It is not declared again here.
//
// Rules of every message in this file:
//  * Coordinates are normalized to the displayed image (after the orientation tag is applied):
//    0.0 is the left or top edge, 1.0 the right or bottom edge. x grows right, y grows down.
//  * A Box, a text Quad and a pose key point are clamped to 0.0 to 1.0. Face points, mesh points,
//    the corners of an oriented box and the rectangle of a mask grid are NOT clamped: they may lie
//    outside the image. Each such field says so.
//  * Class identity is the class NAME, from the list of the model that answered. No class number
//    is a field of this contract.
//  * A vector is float32 and always travels with its VectorSpace.
//  * Nothing is stored by any method.
//  * Once frozen as v1, a change may only add a field, a method or an enum value. Numbers are never
//    reused.
//  * Bounds: `max N` is the hard ceiling. A string with no bound beside it holds at most 128 bytes
//    (a class name 256, a client_ref 64). A response list that answers a request list has exactly
//    the request list's length.
//  * Every enum may gain values. A client must treat an unknown value as *_UNSPECIFIED.
//
// What a caller sends as gRPC metadata on every call, of this service and of layer 1:
//   authorization: Bearer <the client's secret>
//   op-client: <the client's name>
//   op-queue-class: live | interactive | bulk | backfill      (absent: bulk)
// and it sets a deadline (the grpc-timeout header) on every call. The liveness call of layer 1
// (ServerLive) is the one call that needs no secret.
syntax = "proto3";

package op.vision.v1alpha1;

import "google/protobuf/duration.proto";

service Vision {
  // What this engine serves for this caller. Cheap, never queued, safe to poll.
  rpc Capabilities(CapabilitiesRequest) returns (CapabilitiesResponse);

  // One image in, one typed result out.
  rpc Detect(DetectRequest) returns (DetectResponse);
  rpc Pose(PoseRequest) returns (PoseResponse);
  rpc Segment(SegmentRequest) returns (SegmentResponse);
  rpc Oriented(OrientedRequest) returns (OrientedResponse);
  rpc Classify(ClassifyRequest) returns (ClassifyResponse);
  rpc Plates(PlatesRequest) returns (PlatesResponse);
  rpc Faces(FacesRequest) returns (FacesResponse);
  rpc EmbedImage(EmbedImageRequest) returns (EmbedImageResponse);
  rpc EmbedBoxes(EmbedBoxesRequest) returns (EmbedBoxesResponse);
  rpc SegmentPrompt(SegmentPromptRequest) returns (SegmentPromptResponse);

  // A batch in, one result per item, in request order.
  rpc Text(TextRequest) returns (TextResponse);
  // NOT BUILT in the engine yet: both need a tokenizer inside the engine, which it does not have.
  // Until then the engine answers UNIMPLEMENTED with the reason TASK_NOT_BUILT and the
  // capabilities mark the two tasks as not served. The input stays text: a caller must never
  // need the tokenizer.
  rpc EmbedText(EmbedTextRequest) returns (EmbedTextResponse);
  rpc Score(ScoreRequest) returns (ScoreResponse);

  // One image, several tasks, one decode.
  rpc Analyze(AnalyzeRequest) returns (AnalyzeResponse);

  // One video. The first request message is `start`. A video named by key needs no other
  // message. A clip sent as bytes follows as `chunk` messages of at most 1 MiB, then `end`.
  // Events arrive in media order and the last one is `done`. For a clip sent as bytes no event is
  // sent before `end` has arrived and the checksum holds, so a refused clip never has results.
  rpc AnalyzeVideo(stream AnalyzeVideoRequest) returns (stream AnalyzeVideoEvent);
}

// ---------------------------------------------------------------------------------------------
// Shared types
// ---------------------------------------------------------------------------------------------

// The tasks of this contract. Used in the capabilities answer and in Analyze outcomes.
enum Task {
  TASK_UNSPECIFIED = 0;
  TASK_DETECT = 1;
  TASK_POSE = 2;
  TASK_SEGMENT = 3;
  TASK_ORIENTED = 4;
  TASK_CLASSIFY = 5;
  TASK_TEXT = 6;
  TASK_PLATES = 7;
  TASK_FACES = 8;
  TASK_EMBED_IMAGE = 9;
  TASK_EMBED_BOXES = 10;
  TASK_EMBED_TEXT = 11;
  TASK_SCORE = 12;
  TASK_SEGMENT_PROMPT = 13;
  TASK_ANALYZE = 14;
  TASK_ANALYZE_VIDEO = 15;
}

// An image to work on: its encoded file, or a file the engine reads itself.
message ImageSource {
  oneof source {
    // The encoded image file (JPEG, PNG, and the other formats the capabilities list).
    // max: limits.max_image_bytes, and never more than limits.max_message_bytes of the whole message.
    bytes content = 1;
    // A file under a mount this client was given.
    FileKey key = 2;
  }
}

// A file named by key, with the claim that it is the file the caller means.
message FileKey {
  // Relative key under one of the caller's mounts. max 1024 bytes. No "..", no leading "/".
  string key = 1;
  // The file's size. The engine refuses a file of another size (reason SOURCE_CHANGED).
  int64 size_bytes = 2;
  // The sampled content hash, 32 lowercase hexadecimal characters. Empty: size alone is the claim.
  string content_hash = 3;
}

// The photo's own displayed size in pixels (after orientation). Not the size of a reduced decode
// the engine may have worked on.
message ImageInfo {
  int32 width_px = 1;
  int32 height_px = 2;
}

// Axis-aligned box, normalized. x1 <= x2 and y1 <= y2. Clamped to 0.0 to 1.0, except where the
// field that holds it says "not clamped".
message Box {
  float x1 = 1;
  float y1 = 2;
  float x2 = 3;
  float y2 = 4;
}

// A point, normalized. Inside 0.0 to 1.0 only where the field that holds it says "clamped".
message Point {
  float x = 1;
  float y = 2;
}

// The four corners of a text line, normalized and clamped. Clockwise in the image, starting at the
// upper of the two leftmost corners: top_left and bottom_left are the two corners with the
// smallest x, the upper one first; top_right and bottom_right the other two. The order is image
// geometry. It does not say which way the text reads. Used for text only.
message Quad {
  Point top_left = 1;
  Point top_right = 2;
  Point bottom_right = 3;
  Point bottom_left = 4;
}

// The model that produced an answer.
message ModelRef {
  // The served model name. max 128 bytes.
  string name = 1;
  // The revision of its weights: the manifest's content hash. max 128 bytes.
  string revision = 2;
}

// A vector space. Two vectors may be compared only when name and revision are both equal.
message VectorSpace {
  // The space name of the registry, for example the image space of the library. max 128 bytes.
  string name = 1;
  // The length of every vector in it. max 4096.
  int32 dimension = 2;
  // The model whose weights define the space.
  ModelRef model = 3;
  // True: every vector has length 1, so a dot product is the cosine.
  bool unit_length = 4;
}

// One vector. `values` has exactly VectorSpace.dimension entries, or none when no vector was made.
message Vector {
  repeated float values = 1; // max 4096
}

// A class with its score.
message ClassScore {
  string class_name = 1; // max 256 bytes
  float score = 2;       // 0.0 to 1.0
}

// How one item of a batch ended.
enum ItemState {
  ITEM_STATE_UNSPECIFIED = 0;
  ITEM_STATE_OK = 1;
  // The item has no result. `reason` says why. The other items are not affected.
  ITEM_STATE_FAILED = 2;
}

message ItemStatus {
  ItemState state = 1;
  // An UPPER_SNAKE_CASE reason of plan 37 section C, empty when OK. max 63 bytes.
  string reason = 2;
  // Set when the item failed for a passing cause (MEMORY_BUDGET): send the item again after this.
  google.protobuf.Duration retry_delay = 3;
}

// Where a derived row's box came from.
message BoxOrigin {
  // TASK_UNSPECIFIED: the request's own list of boxes. TASK_DETECT or TASK_POSE inside Analyze:
  // that task's result rows of the same call.
  Task task = 1;
  // Index into that list.
  int32 index = 2;
}

// Suppression and filtering of a detector's rows. An unset field means the model's own stored value.
message BoxFilter {
  optional float score_min = 1;      // 0.0 to 1.0
  optional float iou = 2;            // 0.0 to 1.0
  optional int32 max_results = 3;    // 1 to 1000
  optional bool class_agnostic = 4;
  // Keep only these classes. Empty: every class. A name the model does not have is refused.
  repeated string class_names = 5;   // max 256 names of max 256 bytes
}

// ---------------------------------------------------------------------------------------------
// Detect
// ---------------------------------------------------------------------------------------------

message DetectSpec {
  // The detector. Empty: the engine's default detector.
  string model = 1;
  BoxFilter filter = 2;
}

message Detection {
  Box box = 1;
  string class_name = 2;
  float score = 3;
}

message DetectResult {
  ModelRef model = 1;
  repeated Detection detections = 2; // max 1000
}

message DetectRequest {
  // The caller's own reference for this call. Echoed in the response and written to the engine's
  // log. max 64 bytes. It is not a deduplication key and promises no idempotency.
  string client_ref = 1;
  ImageSource image = 2;
  DetectSpec spec = 3;
}

message DetectResponse {
  string client_ref = 1;
  ImageInfo image = 2;
  DetectResult result = 3;
}

// ---------------------------------------------------------------------------------------------
// Pose
// ---------------------------------------------------------------------------------------------

message PoseSpec {
  string model = 1;
  BoxFilter filter = 2;
}

message Keypoint {
  // The point's name from the model's own list, for example "left_shoulder". max 64 bytes.
  string name = 1;
  // Clamped.
  Point point = 2;
  // The model's visibility of the point, 0.0 to 1.0. Not a confidence in its place.
  float score = 3;
}

message Person {
  Box box = 1;
  float score = 2;
  repeated Keypoint keypoints = 3; // max 256
}

message PoseResult {
  ModelRef model = 1;
  repeated Person people = 2; // max 1000
}

message PoseRequest {
  string client_ref = 1;
  ImageSource image = 2;
  PoseSpec spec = 3;
}

message PoseResponse {
  string client_ref = 1;
  ImageInfo image = 2;
  PoseResult result = 3;
}

// ---------------------------------------------------------------------------------------------
// Segment (instance masks from a segment model)
// ---------------------------------------------------------------------------------------------

message SegmentSpec {
  string model = 1;
  BoxFilter filter = 2;
}

// A bit grid laid over a rectangle. A set bit is inside the object.
message MaskGrid {
  int32 width_cells = 1;  // 1 to 256 (the engine answers 160)
  int32 height_cells = 2; // 1 to 256 (the engine answers 160)
  // One bit a cell, row by row with no padding between rows. Cell (row, column) is point
  // row * width_cells + column. It is bit (point % 8) of byte (point / 8): least significant bit
  // first. Length is ceil(width_cells * height_cells / 8). max 8192 bytes.
  bytes bits = 3;
  // The rectangle the grid covers: the object's box BEFORE it was clamped. Not clamped: it may
  // pass the image edge. Cell centres are at (column + 0.5) / width_cells of its width and
  // (row + 0.5) / height_cells of its height. Laying the grid over the clamped `box` instead
  // would stretch the mask of an object cut by the edge.
  Box grid_box = 4;
}

message SegmentedObject {
  Box box = 1;
  string class_name = 2;
  float score = 3;
  MaskGrid mask = 4;
}

message SegmentResult {
  ModelRef model = 1;
  repeated SegmentedObject objects = 2; // max 1000
}

message SegmentRequest {
  string client_ref = 1;
  ImageSource image = 2;
  SegmentSpec spec = 3;
}

message SegmentResponse {
  string client_ref = 1;
  ImageInfo image = 2;
  SegmentResult result = 3;
}

// ---------------------------------------------------------------------------------------------
// Oriented boxes
// ---------------------------------------------------------------------------------------------

message OrientedSpec {
  string model = 1;
  BoxFilter filter = 2;
}

message OrientedBox {
  // The four corners, normalized and NOT clamped: a box across the edge keeps corners outside
  // 0.0 to 1.0. Corners are used, not centre and size, because a rotated width in normalized
  // units has no single meaning on an image that is not square.
  //
  // Order. The box is first put into its canonical form: `w` is the longer side and its angle is
  // in [-pi/4, 3pi/4) (a square's in [-pi/4, pi/4)). With c the centre, u half of w along the
  // angle and v half of the shorter side across it, the corners are c+u+v, c+u-v, c-u-v, c-u+v.
  // At angle 0 that is bottom right, top right, top left, bottom left. So corners[0] to
  // corners[1] is always a SHORTER side. No angle is answered: the corners hold it.
  repeated Point corners = 1; // exactly 4
  // The upright box around the four corners, clamped. Crops are cut from this.
  Box bounds = 2;
  string class_name = 3;
  float score = 4;
}

message OrientedResult {
  ModelRef model = 1;
  repeated OrientedBox boxes = 2; // max 1000
}

message OrientedRequest {
  string client_ref = 1;
  ImageSource image = 2;
  OrientedSpec spec = 3;
}

message OrientedResponse {
  string client_ref = 1;
  ImageInfo image = 2;
  OrientedResult result = 3;
}

// ---------------------------------------------------------------------------------------------
// Classify
// ---------------------------------------------------------------------------------------------

message ClassifySpec {
  string model = 1;
  // Classify each of these boxes. Empty in a Classify call: the whole image. Empty in Analyze:
  // the rows of `detect`, then the rows of `pose`, of the same call (at least one of the two must
  // be asked, or the call is refused). The first 1000 are taken and `truncated` is set.
  repeated Box boxes = 2; // max 1000
  // How many classes per region, best first. 0 means 1. max 5.
  int32 top_k = 3;
}

message ClassifiedRegion {
  // Unset for the whole image.
  Box box = 1;
  // Where `box` came from. Unset for the whole image.
  BoxOrigin origin = 4;
  // Best first. Empty when `classified` is false.
  repeated ClassScore classes = 2; // max 5
  // False: the region was too small or outside the image, and was not classified.
  bool classified = 3;
}

message ClassifyResult {
  ModelRef model = 1;
  // One per box, in the order of the boxes, or exactly one for the whole image.
  repeated ClassifiedRegion regions = 2; // max 1000
  // True: more than 1000 derived boxes existed and the rest were left out.
  bool truncated = 3;
}

message ClassifyRequest {
  string client_ref = 1;
  ImageSource image = 2;
  ClassifySpec spec = 3;
}

message ClassifyResponse {
  string client_ref = 1;
  ImageInfo image = 2;
  ClassifyResult result = 3;
}

// ---------------------------------------------------------------------------------------------
// Text
// ---------------------------------------------------------------------------------------------

message TextSpec {
  // The most lines to return per image. Unset: every line found. max 4096. (The detector of today
  // keeps at most 3000 regions per image.)
  optional int32 max_lines = 1;
}

message TextLine {
  Quad quad = 1;
  string text = 2;            // max 4096 bytes
  // The reader's confidence in the text, 0.0 to 1.0.
  float score = 3;
  // The detector's confidence in the line's place, 0.0 to 1.0.
  float detector_score = 4;
}

message TextResult {
  // The reading models (detector first, then reader).
  repeated ModelRef models = 1; // max 4
  // In reading order.
  repeated TextLine lines = 2;  // max 4096
  // True: more lines were found than returned. The lines left out are those with the LOWEST
  // detector scores, not the last ones in reading order.
  bool truncated = 3;
}

message TextPage {
  ItemStatus status = 1;
  ImageInfo image = 2;
  TextResult result = 3;
}

message TextRequest {
  string client_ref = 1;
  // max: limits.max_text_images (ceiling 64). The whole message stays under limits.max_message_bytes.
  repeated ImageSource images = 2;
  TextSpec spec = 3;
}

message TextResponse {
  string client_ref = 1;
  // One per image, in request order.
  repeated TextPage pages = 2; // max 64
}

// ---------------------------------------------------------------------------------------------
// Plates
// ---------------------------------------------------------------------------------------------

message PlatesSpec {
  // Look for plates only inside these boxes (vehicles). Empty, with vehicle_classes empty too:
  // the whole image.
  repeated Box vehicle_boxes = 1; // max 256
  // Analyze only, with vehicle_boxes empty: look inside the rows of `detect` of the same call
  // whose class is one of these (`detect` must be asked). The 256 best by score are taken and
  // `truncated` is set. Refused in a Plates call.
  repeated string vehicle_classes = 2; // max 64
}

message Plate {
  Box box = 1;
  // The characters read. Empty when the plate was found and could not be read.
  string text = 2;       // max 32 bytes
  // The reader's confidence in the text, 0.0 to 1.0.
  float score = 3;
  // The detector's confidence in the plate's place.
  float detector_score = 4;
  // The vehicle box the plate was found in. Unset when the whole image was searched.
  BoxOrigin vehicle = 5;
}

message PlatesResult {
  repeated ModelRef models = 1; // max 4
  repeated Plate plates = 2;    // max 256
  // True: more than 256 vehicle rows matched and the rest were not searched.
  bool truncated = 3;
}

message PlatesRequest {
  string client_ref = 1;
  ImageSource image = 2;
  PlatesSpec spec = 3;
}

message PlatesResponse {
  string client_ref = 1;
  ImageInfo image = 2;
  PlatesResult result = 3;
}

// ---------------------------------------------------------------------------------------------
// Faces
// ---------------------------------------------------------------------------------------------

message FacesSpec {
  optional float score_min = 1;   // 0.0 to 1.0
  optional int32 max_faces = 2;   // 1 to 512
  // Also return an identity vector per face.
  bool identity_vectors = 3;
  // Also return the expression scores per face.
  bool expressions = 4;
  // Also return the dense face mesh per face.
  bool mesh = 5;
}

message Expressions {
  float eyes_closed = 1; // 0.0 to 1.0
  float smile = 2;       // 0.0 to 1.0
}

// A mesh point: x and y normalized to the image, z in the same scale as x, relative to the face.
message MeshPoint {
  float x = 1;
  float y = 2;
  float z = 3;
}

message Face {
  // Clamped. A face whose clamped box has no area is not answered.
  Box box = 1;
  // Left eye, right eye, nose, left mouth corner, right mouth corner, as seen in the image.
  // NOT clamped: a point of a face at the edge may lie outside 0.0 to 1.0.
  repeated Point five_points = 2; // exactly 5
  float score = 3;
  // 0.0 to 1.0, from the box alone: its share of the image, its distance to the image edge and
  // its aspect. It says nothing about focus.
  float quality = 4;
  // How sharp the face is. Unset when not measured.
  optional float sharpness = 8;
  // Set with identity_vectors. Empty values when the face was too poor to embed.
  Vector identity = 5;
  // Set with expressions, unset when not measured for this face.
  Expressions expressions = 6;
  // Set with mesh. NOT clamped.
  repeated MeshPoint mesh_points = 7; // max 478
}

message FacesResult {
  repeated ModelRef models = 1; // max 4
  repeated Face faces = 2;      // max 512
  // The space of Face.identity. Set with identity_vectors.
  VectorSpace identity_space = 3;
  // True: more faces were found than max_faces.
  bool truncated = 4;
}

message FacesRequest {
  string client_ref = 1;
  ImageSource image = 2;
  FacesSpec spec = 3;
}

message FacesResponse {
  string client_ref = 1;
  ImageInfo image = 2;
  FacesResult result = 3;
}

// ---------------------------------------------------------------------------------------------
// Embedding
// ---------------------------------------------------------------------------------------------

message EmbedImageSpec {
  // The space to embed into. Empty: the engine's default image space.
  string space = 1; // max 128 bytes
}

message EmbedImageResult {
  VectorSpace space = 1;
  Vector vector = 2;
}

message EmbedImageRequest {
  string client_ref = 1;
  ImageSource image = 2;
  EmbedImageSpec spec = 3;
}

message EmbedImageResponse {
  string client_ref = 1;
  ImageInfo image = 2;
  EmbedImageResult result = 3;
}

message EmbedBoxesSpec {
  string space = 1;
  // Empty in an EmbedBoxes call is refused. Empty in Analyze: the rows of `detect`, then the rows
  // of `pose` (at least one of the two must be asked). The first 1000 are taken.
  repeated Box boxes = 2; // max 1000
}

message BoxVector {
  Box box = 1;
  // Empty values when `embedded` is false.
  Vector vector = 2;
  // False: the box was too small or outside the image.
  bool embedded = 3;
  // Where `box` came from.
  BoxOrigin origin = 4;
}

message EmbedBoxesResult {
  VectorSpace space = 1;
  // One per box, in the order of the boxes.
  repeated BoxVector vectors = 2; // max 1000
  // True: more than 1000 derived boxes existed and the rest were left out.
  bool truncated = 3;
}

message EmbedBoxesRequest {
  string client_ref = 1;
  ImageSource image = 2;
  EmbedBoxesSpec spec = 3;
}

message EmbedBoxesResponse {
  string client_ref = 1;
  ImageInfo image = 2;
  EmbedBoxesResult result = 3;
}

// Text in the IMAGE space: the text tower paired with the image tower, for searching images by
// words. General text embedding (passages, transcripts) is not this method.
message EmbedTextRequest {
  string client_ref = 1;
  // max: limits.max_texts (ceiling 256), each max 2048 bytes of UTF-8.
  repeated string texts = 2;
  string space = 3;
}

message TextVector {
  Vector vector = 1;
  // True: the text was longer than the tower reads and its end was cut off.
  bool truncated = 2;
}

message EmbedTextResponse {
  string client_ref = 1;
  VectorSpace space = 2;
  // One per text, in request order.
  repeated TextVector vectors = 3; // max 256
}

// Similarity of each image to each text, in one image space.
message ScoreRequest {
  string client_ref = 1;
  repeated ImageSource images = 2; // max: limits.max_score_images (ceiling 64)
  repeated string texts = 3;       // max: limits.max_texts (ceiling 256), each max 2048 bytes
  string space = 4;
}

message ScoreResponse {
  string client_ref = 1;
  VectorSpace space = 2;
  // One per image, in request order. Read this FIRST: a failed image has a row of zeros, which
  // would otherwise read as a real similarity.
  repeated ItemStatus image_status = 3; // max 64
  // Cosine similarity, -1.0 to 1.0, row-major: entry [i * texts + t] is image i against text t.
  repeated float similarities = 4; // max 64 * 256
}

// ---------------------------------------------------------------------------------------------
// Prompt segmentation
// ---------------------------------------------------------------------------------------------

message Prompt {
  string text = 1;                     // max 512 bytes
  optional int32 max_candidates = 2;   // 1 to 128
  optional float score_min = 3;        // 0.0 to 1.0
}

message PromptCandidate {
  Box box = 1;
  float score = 2;
  // The outline of the mask. Empty without want_outlines, or when the outline degenerates.
  repeated Point outline = 3; // max 4096
}

message PromptResult {
  repeated PromptCandidate candidates = 1; // max 128
  // One prompt can fail while the others succeed.
  ItemStatus status = 2;
}

message SegmentPromptRequest {
  string client_ref = 1;
  ImageSource image = 2;
  repeated Prompt prompts = 3; // max 32
  bool want_outlines = 4;
}

message SegmentPromptResponse {
  string client_ref = 1;
  ImageInfo image = 2;
  ModelRef model = 3;
  // One per prompt, in request order.
  repeated PromptResult results = 4; // max 32
}

// ---------------------------------------------------------------------------------------------
// Analyze: several tasks on one decode
// ---------------------------------------------------------------------------------------------

// Run `task` only when `detect` of the same call found one of these classes. Refused as
// REQUEST_MALFORMED: a condition when `detect` is not asked, one that names a task that is not
// asked, one that names TASK_DETECT, and two conditions for one task.
message Condition {
  Task task = 1;
  repeated string class_names = 2; // 1 to 256 names of max 256 bytes
}

enum TaskState {
  TASK_STATE_UNSPECIFIED = 0;
  // The task ran. Its result is set, possibly with no rows.
  TASK_STATE_OK = 1;
  // Its condition did not hold. Not a failure.
  TASK_STATE_SKIPPED = 2;
  // Its model is off or not installed on this engine. `reason` says which.
  TASK_STATE_DISABLED = 3;
  // It failed. `reason` says why. The other tasks are not affected. A task whose source task
  // failed is FAILED with DEPENDENCY_FAILED.
  TASK_STATE_FAILED = 4;
}

message TaskOutcome {
  Task task = 1;
  TaskState state = 2;
  string reason = 3; // max 63 bytes
  // Set when the task failed for a passing cause: ask again after this.
  google.protobuf.Duration retry_delay = 4;
}

message AnalyzeRequest {
  string client_ref = 1;
  ImageSource image = 2;
  // A set field asks for that task. At least one must be set.
  DetectSpec detect = 3;
  PoseSpec pose = 4;
  SegmentSpec segment = 5;
  OrientedSpec oriented = 6;
  ClassifySpec classify = 7;
  TextSpec text = 8;
  PlatesSpec plates = 9;
  FacesSpec faces = 10;
  EmbedImageSpec embed_image = 11;
  EmbedBoxesSpec embed_boxes = 12;
  repeated Condition conditions = 13; // max 16, at most one per task
}

message AnalyzeResponse {
  string client_ref = 1;
  ImageInfo image = 2;
  // One per requested task.
  repeated TaskOutcome outcomes = 3; // max 16
  // Set exactly when the task's outcome is OK.
  DetectResult detect = 4;
  PoseResult pose = 5;
  SegmentResult segment = 6;
  OrientedResult oriented = 7;
  ClassifyResult classify = 8;
  TextResult text = 9;
  PlatesResult plates = 10;
  FacesResult faces = 11;
  EmbedImageResult embed_image = 12;
  EmbedBoxesResult embed_boxes = 13;
}

// ---------------------------------------------------------------------------------------------
// AnalyzeVideo
// ---------------------------------------------------------------------------------------------

message AnalyzeVideoRequest {
  oneof part {
    VideoStart start = 1;
    VideoChunk chunk = 2;
    VideoEnd end = 3;
  }
}

// A clip sent as bytes: what will follow as chunks.
message ClipUpload {
  // The whole clip's size. max: limits.max_clip_bytes. Chunks must add up to exactly this.
  int64 size_bytes = 1;
  // SHA-256 of the whole clip, 64 lowercase hexadecimal characters. The engine checks it at `end`.
  string sha256 = 2;
}

message Sampling {
  // Time between sampled frames. Unset: the engine's default.
  google.protobuf.Duration every = 1;
  // Where to start in the media. Unset: the beginning.
  google.protobuf.Duration start_offset = 2;
  // The most sampled frames to answer. 0: limits.max_video_frames.
  int32 max_frames = 3;
}

message VideoStart {
  string client_ref = 1;
  oneof source {
    FileKey key = 2;
    ClipUpload upload = 3;
  }
  Sampling sampling = 4;
  // A set field asks for that task on every sampled frame.
  DetectSpec detect = 5;
  FacesSpec faces = 6;
  TextSpec text = 7;
  EmbedImageSpec embed_frame = 8;
  // Follow objects (and faces) across frames and report each track when it ends. Needs detect.
  bool tracks = 9;
  // The space of a track's appearance vector. Empty: no appearance vector.
  string track_space = 10;
}

message VideoChunk {
  // The position of `data` in the clip. Chunks arrive in order with no gap.
  int64 offset_bytes = 1;
  bytes data = 2; // 1 byte to 1 MiB (1,048,576 bytes)
}

message VideoEnd {}

message TrackedDetection {
  // Counts from 1 per call in order of first sight. 0: no track.
  int32 track_number = 1;
  Detection detection = 2;
}

message FrameResult {
  // The frame's time from the start of the media.
  google.protobuf.Duration time_offset = 1;
  ImageInfo image = 2;
  repeated TaskOutcome outcomes = 3;        // max 16
  repeated TrackedDetection objects = 4;    // max 1000
  FacesResult faces = 5;
  TextResult text = 6;
  EmbedImageResult embed_frame = 7;
}

message TrackEnded {
  int32 track_number = 1;
  string class_name = 2;
  // First and last sight of the object, each counted from the start of the media.
  google.protobuf.Duration start_offset = 3;
  google.protobuf.Duration end_offset = 4;
  // The frame (counted from the start of the media) and box where the object was seen best.
  google.protobuf.Duration best_offset = 5;
  Box best_box = 6;
  float score = 7;
  int32 frame_count = 8;
  // Set with track_space. Empty values when no vector was made.
  Vector appearance = 9;
}

message VideoDone {
  int64 frames_decoded_count = 1;
  int64 frames_answered_count = 2;
  // True: sampling stopped at max_frames before the media ended.
  bool truncated = 3;
  // The space of TrackEnded.appearance, when any was made.
  VectorSpace track_space = 4;
}

message AnalyzeVideoEvent {
  oneof event {
    FrameResult frame = 1;
    TrackEnded track = 2;
    // Always the last event of a call that succeeds.
    VideoDone done = 3;
  }
}

// ---------------------------------------------------------------------------------------------
// Capabilities
// ---------------------------------------------------------------------------------------------

message CapabilitiesRequest {}

enum ModelState {
  MODEL_STATE_UNSPECIFIED = 0;
  // In memory, answers at once.
  MODEL_STATE_LOADED = 1;
  // Installed, loaded on first use. The first call waits for the load.
  MODEL_STATE_ON_DEMAND = 2;
  // Installed and switched off by the operator.
  MODEL_STATE_OFF = 3;
  // Not installed on this engine.
  MODEL_STATE_NOT_INSTALLED = 4;
}

enum Executor {
  EXECUTOR_UNSPECIFIED = 0;
  // The engine's own kernels.
  EXECUTOR_NATIVE = 1;
  // A vendor's inference library, with an engine built for this card.
  EXECUTOR_VENDOR = 2;
  // A separate process the engine forwards to.
  EXECUTOR_SIDECAR = 3;
}

enum Precision {
  PRECISION_UNSPECIFIED = 0;
  PRECISION_FP16 = 1;
  PRECISION_FP32 = 2;
}

message ModelCapability {
  ModelRef model = 1;
  ModelState state = 2;
  Executor executor = 3;
  Precision precision = 4;
  // True: `model` is what a request with an empty model name gets for this task.
  bool default_model = 5;
  // The model's class list, by name. Empty for a model with no classes.
  repeated string class_names = 6; // max 10000 names of max 256 bytes
  // The model's key point names, for a pose model.
  repeated string keypoint_names = 7; // max 256
}

message TaskCapability {
  Task task = 1;
  // True: at least one model of the task is LOADED or ON_DEMAND, and the method is served.
  bool served = 2;
  // Why not, when `served` is false. A reason of plan 37 section C. max 63 bytes.
  string reason = 3;
  repeated ModelCapability models = 4; // max 64
  // The most items one call of this task may carry (images, texts, boxes), where the task has a batch.
  int32 max_items = 5;
}

message Limits {
  // The largest request or response message.
  int64 max_message_bytes = 1;
  // The largest encoded image.
  int64 max_image_bytes = 2;
  // The largest image by decoded pixels (width times height).
  int64 max_image_pixels = 3;
  // The largest clip sent as bytes, and the largest chunk (never above 1 MiB).
  int64 max_clip_bytes = 4;
  int32 max_chunk_bytes = 5;
  int32 max_video_frames = 6;
  int32 max_text_images = 7;
  int32 max_texts = 8;
  int32 max_score_images = 9;
  // The deadline the engine applies when a call sets none, and the longest it accepts.
  google.protobuf.Duration default_deadline = 10;
  google.protobuf.Duration max_deadline = 11;
  // The image file formats the engine decodes, as lowercase names ("jpeg", "png", "heic", ...).
  repeated string image_formats = 12; // max 64 names of max 16 bytes
}

// What the engine knows of the caller.
message Caller {
  string name = 1; // max 64 bytes
  // The highest queue class the caller may ask for: "live", "interactive", "bulk" or "backfill".
  string max_queue_class = 2;
  // The caller's own in-flight limit.
  int32 max_in_flight = 3;
  // The mounts the caller may name in a FileKey. Empty: bytes only.
  repeated string mounts = 4; // max 64 names of max 128 bytes
  // True: the caller may use the repository calls of layer 1 (load, unload, index).
  bool operator = 5;
}

message Card {
  // The card's product name as the driver gives it. max 128 bytes.
  string name = 1;
  int64 memory_total_bytes = 2;
  // The engine's memory budget on the card, and what its models hold of it now.
  int64 memory_budget_bytes = 3;
  int64 memory_held_bytes = 4;
}

message CapabilitiesResponse {
  // The contract: major is the 1 of the package name. Minor counts additions since the freeze
  // and is 0 in the alpha package.
  int32 contract_major = 1;
  int32 contract_minor = 2;
  // The engine's own build version, for bug reports. max 64 bytes.
  string engine_version = 3;
  repeated TaskCapability tasks = 4;     // one per value of Task, max 64
  repeated VectorSpace spaces = 5;       // max 64
  // The space an empty `space` field means, for images and for identity vectors.
  string default_image_space = 6;
  string identity_space = 7;
  Limits limits = 8;
  // The queue classes this engine has, highest first.
  repeated string queue_classes = 9;     // max 8 names of max 16 bytes
  Caller caller = 10;
  Card card = 11;
}
```

## Notes on the text

- **Request and response per method.** Each method has its own request and response message, so a method can
  grow without touching another. The `…Spec` and `…Result` messages are shared between a single-task method and
  `Analyze`, so the two can never drift apart.
- **`optional`.** Used wherever "not set" must differ from zero (a threshold of 0.0 is a real value). The
  protobuf guide recommends `optional` over implicit presence for this
  ([proto3 guide, field presence](https://protobuf.dev/programming-guides/proto3/)).
- **`Box` in Rust.** A user who writes `use v1alpha1::*` shadows the standard `Box` with the message. The
  generated code uses full paths and is safe. The crate README says so.
- **Enums.** Every enum starts with `*_UNSPECIFIED = 0` and every value carries the enum's name as prefix
  ([AIP-126](https://google.aip.dev/126)). Enums that appear in answers say that they may grow
  ([AIP-180](https://google.aip.dev/180)).
- **Units in names.** `_bytes`, `_px`, `_rad`, `_count`, `_cells`, and `Duration` for every time
  ([AIP-141](https://google.aip.dev/141), [AIP-142](https://google.aip.dev/142)). No unsigned integer field
  (AIP-141).
- **Geometry, read in the code on 25 Dec 2026** (the review found the first draft wrong on all four):
  - *Text quad.* `mini_box` in `engine/crates/frame_engine/src/branches/ocr/min_rect.rs` sorts the four
    corners by x and takes the upper of the two leftmost as the first. A tall line is turned only when it is
    cut for the reader (`is_tall` in `branches/ocr/lines.rs`). The answered quad is not turned.
  - *Oriented box.* `canonical` and `corners` in `engine/crates/frame_engine/src/branches/obb.rs` and the
    comment on `OBB_CORNERS` and `OBB_BOXES` in `src/domain/frame_engine_outputs.py`, both on the lane
    `fam-route-obb` (uncommitted there, so they may still change). The engine answers Ultralytics' corner
    order, no angle, corners not clamped, and upright bounds clamped.
  - *Mask grid.* "The mask form" in [plan 34](34_engine_families_and_kernels_plan.md): 160 by 160 bits over
    the row's box, least significant bit first, 3,200 bytes. The reference is
    `grid[point / 8] |= 1 << (point % 8)` with `point = i * MASK_GRID + j` in
    `engine/crates/gpu_nn/src/reference/segpose.rs` on the lane `fam-masks-kernel`.
  - *Faces.* `to_source` in `engine/crates/frame_engine/src/branches/faces/scrfd.rs` maps boxes and landmarks
    with no clamp. `src/services/engine_faces.py` clips the box, drops a face with no area left and leaves the
    landmarks. `_quality` there is size share, edge margin and aspect.
- **Checked by the review, no longer open:** the pure-Rust protobuf compiler resolves
  `google/protobuf/duration.proto` itself. The side-car takes 32 prompts (`MAX_PROMPTS` in
  `engine/crates/op_segmenter/src/wire.rs`).
- **Still not verified:** whether the dense face mesh can be answered at all (today its network feeds the
  expression scores). Where `Face.sharpness` is computed for a caller of layer 2 (the product computes it
  outside the engine today). The text has still not been through a compiler.
