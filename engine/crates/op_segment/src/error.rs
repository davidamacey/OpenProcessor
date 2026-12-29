//! What can go wrong between a request and its candidates.

/// Why a segmentation could not be answered. The service maps each to a status; a prompt that fails
/// alone carries its error in its own result.
#[derive(Debug, thiserror::Error)]
pub enum SegmentError {
    /// The model is not loaded: still loading, or it failed to load and will not without an operator.
    /// The text is the reason the service reports.
    #[error("{0}")]
    NotReady(String),
    /// The bounded queue in front of the model thread is full.
    #[error("the segmentation queue is full")]
    QueueFull,
    /// The load the job waited for was refused: the card has no room for the model now.
    #[error("The segmenter is waiting for memory on the graphics card.")]
    WaitingForMemory,
    /// The model thread has stopped.
    #[error("the segmenter has stopped")]
    Stopped,
    /// The submitted image cannot be decoded or is out of bounds.
    #[error("{0}")]
    BadImage(String),
    /// One prompt of a request is not acceptable.
    #[error("{0}")]
    BadPrompt(String),
    /// A mask's run lengths do not fit the answer: its own, or those of the masks before it.
    #[error("the mask has too many runs for one answer")]
    TooManyRuns,
    /// The model failed on this image or prompt.
    #[error("segmentation failed: {0}")]
    Model(String),
}
