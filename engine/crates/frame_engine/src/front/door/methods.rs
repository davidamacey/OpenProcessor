//! Every method a port of the engine answers, and what the door asks of its caller. The table is
//! closed: a path that is not in it is refused, so a new method of a service cannot be reached until
//! somebody decided who may call it (a test holds the table to the services).

/// What a method asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Rule {
    /// Nothing: whether the process lives.
    Open,
    /// A client. It asks about the engine and costs nothing, so it takes no slot.
    Client,
    /// A client, and one of its calls in flight.
    Counted,
    /// An operator.
    Operator,
    /// An operator, and one of its calls in flight.
    OperatorCounted,
}

impl Rule {
    /// Whether the call takes one of its client's slots.
    pub(super) const fn counted(self) -> bool {
        matches!(self, Self::Counted | Self::OperatorCounted)
    }

    /// Whether only an operator may call it.
    pub(super) const fn operators_only(self) -> bool {
        matches!(self, Self::Operator | Self::OperatorCounted)
    }
}

/// The paths of the methods and their rules, the busiest first. The video service's `Analyse` takes a
/// path of the container and answers pictures, so it is the product's own.
const METHODS: [(&str, Rule); 30] = [
    (
        "/inference.GRPCInferenceService/ModelInfer",
        Rule::OperatorCounted,
    ),
    ("/inference.GRPCInferenceService/ModelReady", Rule::Client),
    ("/inference.GRPCInferenceService/ServerLive", Rule::Open),
    ("/inference.GRPCInferenceService/ServerReady", Rule::Client),
    (
        "/inference.GRPCInferenceService/ModelMetadata",
        Rule::Client,
    ),
    ("/inference.GRPCInferenceService/ModelConfig", Rule::Client),
    (
        "/inference.GRPCInferenceService/ModelStatistics",
        Rule::Client,
    ),
    (
        "/inference.GRPCInferenceService/RepositoryIndex",
        Rule::Client,
    ),
    (
        "/inference.GRPCInferenceService/RepositoryModelLoad",
        Rule::Operator,
    ),
    (
        "/inference.GRPCInferenceService/RepositoryModelUnload",
        Rule::Operator,
    ),
    ("/op.vision.v1beta1.VisionService/Analyze", Rule::Counted),
    ("/op.vision.v1beta1.VisionService/Detect", Rule::Counted),
    ("/op.vision.v1beta1.VisionService/Pose", Rule::Counted),
    ("/op.vision.v1beta1.VisionService/Segment", Rule::Counted),
    ("/op.vision.v1beta1.VisionService/Oriented", Rule::Counted),
    ("/op.vision.v1beta1.VisionService/Classify", Rule::Counted),
    ("/op.vision.v1beta1.VisionService/Plates", Rule::Counted),
    ("/op.vision.v1beta1.VisionService/Faces", Rule::Counted),
    ("/op.vision.v1beta1.VisionService/EmbedImage", Rule::Counted),
    ("/op.vision.v1beta1.VisionService/EmbedBoxes", Rule::Counted),
    (
        "/op.vision.v1beta1.VisionService/SegmentPrompt",
        Rule::Counted,
    ),
    ("/op.vision.v1beta1.VisionService/Text", Rule::Counted),
    ("/op.vision.v1beta1.VisionService/EmbedText", Rule::Counted),
    ("/op.vision.v1beta1.VisionService/Score", Rule::Counted),
    (
        "/op.vision.v1beta1.VisionService/AnalyzeVideo",
        Rule::Counted,
    ),
    (
        "/op.vision.v1beta1.VisionService/Capabilities",
        Rule::Client,
    ),
    ("/op.video_engine.v1.VideoEngine/Status", Rule::Client),
    ("/op.video_engine.v1.VideoEngine/Analyse", Rule::Operator),
    ("/op.video_engine.v1.VideoEngine/Cancel", Rule::Operator),
    ("/op.video_engine.v1.VideoEngine/LoadModel", Rule::Operator),
];

/// The method `path` names, by its last part, and its rule; `None` for a path that is not served.
pub(super) fn find(path: &str) -> Option<(&'static str, Rule)> {
    METHODS
        .iter()
        .find(|(known, _)| *known == path)
        .map(|&(known, rule)| (known.rsplit('/').next().unwrap_or(known), rule))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    /// The servers `build.rs` generated: each names every method it routes by its whole path.
    const KSERVE: &str = include_str!(concat!(env!("OUT_DIR"), "/inference.rs"));
    const VIDEO: &str = include_str!(concat!(env!("OUT_DIR"), "/op.video_engine.v1.rs"));
    /// The contract the vision service's server is generated from.
    const VISION: &str =
        include_str!("../../../../op_vision_proto/proto/op/vision/v1beta1/vision.proto");

    /// The paths of `service` that `generated` holds as text.
    fn routed(generated: &str, service: &str) -> BTreeSet<String> {
        generated
            .split('"')
            .filter(|text| text.starts_with(&format!("/{service}/")))
            .map(str::to_owned)
            .collect()
    }

    /// The paths of the `rpc` lines of `proto`.
    fn declared(proto: &str, service: &str) -> BTreeSet<String> {
        proto
            .lines()
            .filter_map(|line| line.trim().strip_prefix("rpc "))
            .filter_map(|rest| rest.split('(').next())
            .map(|name| format!("/{service}/{name}"))
            .collect()
    }

    #[test]
    fn the_table_is_exactly_the_methods_of_the_three_services() {
        let services = [
            routed(KSERVE, "inference.GRPCInferenceService"),
            routed(VIDEO, "op.video_engine.v1.VideoEngine"),
            declared(VISION, "op.vision.v1beta1.VisionService"),
        ];
        assert_eq!(services.each_ref().map(BTreeSet::len), [10, 4, 16]);
        let served: BTreeSet<String> = services.into_iter().flatten().collect();
        let table: BTreeSet<String> = METHODS.iter().map(|(path, _)| (*path).to_owned()).collect();
        assert_eq!(table, served);
        assert_eq!(table.len(), METHODS.len(), "a path is listed twice");
    }

    #[test]
    fn one_method_is_open_and_whatever_runs_a_model_is_counted() {
        let of = |wanted: Rule| -> Vec<&str> {
            METHODS
                .iter()
                .filter(|(_, rule)| *rule == wanted)
                .filter_map(|(path, _)| find(path).map(|(name, _)| name))
                .collect()
        };
        assert_eq!(of(Rule::Open), ["ServerLive"]);
        assert_eq!(of(Rule::OperatorCounted), ["ModelInfer"]);
        assert_eq!(
            of(Rule::Operator),
            [
                "RepositoryModelLoad",
                "RepositoryModelUnload",
                "Analyse",
                "Cancel",
                "LoadModel"
            ]
        );
        assert_eq!(of(Rule::Counted).len(), 15, "every task of the contract");
        assert_eq!(
            of(Rule::Client),
            [
                "ModelReady",
                "ServerReady",
                "ModelMetadata",
                "ModelConfig",
                "ModelStatistics",
                "RepositoryIndex",
                "Capabilities",
                "Status"
            ]
        );
        assert_eq!(find("/op.vision.v1beta1.VisionService/detect"), None);
        assert_eq!(find("/op.vision.v1beta1.VisionService/Detect/"), None);
        assert_eq!(find(""), None);
    }
}
