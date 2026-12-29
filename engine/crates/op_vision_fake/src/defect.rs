//! Planted defects, one per check of the conformance kit that can be seen red on the fake. Each
//! says which checks it must break; `op_vision_conformance/tests/seen_red.rs` holds the fake to it.

/// The enum and the list of its values from one source, so that no value can miss the list.
macro_rules! defects {
    ($($(#[$doc:meta])* $name:ident,)*) => {
        /// One way the fake can be wrong.
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub enum Defect {
            $($(#[$doc])* $name,)*
        }

        impl Defect {
            /// Every defect.
            pub const ALL: &[Self] = &[$(Self::$name,)*];
        }
    };
}

defects! {
    /// A detection's box reaches past the image. Breaks G1.
    BoxAboveOne,
    /// A face point lies far outside the image. Breaks G2.
    FacePointOutOfRange,
    /// An oriented box's `bounds` are not the box around its corners. Breaks G2.
    OrientedBoundsWrong,
    /// A detection names a class the model does not have. Breaks N1.
    UnknownClassName,
    /// `EmbedImage` answers a vector one value short. Breaks S1 and S2.
    ShortVector,
    /// A refusal for a full caller carries no retry hint. Breaks E1 and Q1.
    NoRetryHint,
    /// A wrong checksum is refused on the wrong status code. Breaks E1.
    ReasonOnWrongCode,
    /// `client_ref` is not echoed. Breaks R1.
    ReferenceNotEchoed,
    /// A call with no secret is answered. Breaks I1.
    NoSecretAccepted,
    /// A class above the caller's is accepted. Breaks I2.
    ClassRankIgnored,
    /// A model name the engine does not have is accepted. Breaks E2 and MK6.
    UnknownModelAccepted,
    /// An unreadable image is answered. Breaks E3.
    CorruptAccepted,
    /// A long `client_ref` is accepted. Breaks B1.
    BoundNotEnforced,
    /// A negative time of a video's sampling is accepted. Breaks B1.
    NegativeTimeAccepted,
    /// A message above the limit is answered `OUT_OF_RANGE`. Breaks E1 and E4.
    DecodeLimitOutOfRange,
    /// A held call is not ended at its deadline by the engine. Breaks D1.
    DeadlineNotKept,
    /// `Analyze` answers other detections than `Detect`. Breaks A2.
    AnalyzeDiffers,
    /// `Analyze` leaves out one outcome. Breaks A1.
    OutcomeMissing,
    /// `Analyze` runs a task whose condition did not hold. Breaks A3.
    ConditionIgnored,
    /// Every call answers from another hash. Breaks R2, S2 and A2 (T1 compares items of one call).
    AnswerChanges,
    /// Pose is marked not served and still answers an empty success. Breaks C2.
    EmptyForUnserved,
    /// `Classify` answers one region too few. Breaks X1.
    RegionMissing,
    /// `EmbedText` answers its vectors in the wrong order. Breaks T1.
    BatchOrderReversed,
    /// A file key with a wrong size is answered. Breaks K1.
    SizeClaimIgnored,
    /// A key is accepted when it begins as a mount does but not with the whole of it. Breaks K2.
    MountPrefixAccepted,
    /// A chunk above 1 MiB is accepted. Breaks V2.
    LargeChunkAccepted,
    /// A frame is sent before the checksum is verified, and again after it. Breaks V2 and M1 to M3.
    FrameBeforeChecksum,
    /// A frame that was answered follows `done` again. Breaks V1 and M1 to M3.
    FrameAfterDone,
    /// A clip above the limit is not refused at `start`. Breaks V3.
    ClipCapIgnored,
    /// A call closed by the caller keeps its place in flight. Breaks V4.
    SlotKeptOnCancel,
    /// The stream has no clock of its own. Breaks V5.
    StreamDeadlineNotKept,
    /// A frame of a clip asked for plates answers none. Breaks P1.
    ClipPlatesDropped,
    /// A plate's box is stated in 0.0 to 1.0 of its vehicle and not of the image. Breaks P2.
    PlateInVehicleCoordinates,
    /// Sampling runs past `end_offset`. Breaks M1.
    EndOffsetIgnored,
    /// The sample times count from zero and not from `start_offset`. Breaks M1.
    GridFromZero,
    /// An `every` of zero is taken for the engine's default. Breaks M2.
    EveryZeroIsDefault,
    /// `done` says `truncated` and not where to go on. Breaks M3.
    NextOffsetMissing,
    /// A mask's runs are written along the rows and not down the columns. Breaks MK4.
    MaskInRowOrder,
    /// A mask's first run is the object and not the background. Breaks MK4.
    MaskFirstRunSet,
    /// A mask has the size of a turned decode and not of the displayed picture. Breaks MK1.
    MaskOfCodedSize,
    /// An exclude point changes nothing. Breaks MK2.
    ExcludeIgnored,
    /// Words with points, or exclude points alone, are answered. Breaks MK3.
    PromptKindsMixed,
    /// A box is answered while the limits say that no model takes one. Breaks MK5.
    BoxAnsweredAtZero,
    /// The refusal of a model name does not say which names are served. Breaks MK6.
    ModelNamesNotListed,
}
