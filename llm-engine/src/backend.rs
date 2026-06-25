use std::io;

/// Unified interface for all model backends.
/// The batcher, policy engine, and group executor work at this level.
pub trait ModelBackend: Send {
    /// Run a forward pass for one or more tokens at the given position.
    /// Returns logits as a flat f32 vector (vocab_size elements per token).
    fn forward(&mut self, tokens: &[u32], pos_offset: usize) -> io::Result<Vec<f32>>;

    /// Vocabulary size (output dimension of logits).
    fn vocab_size(&self) -> usize;

    /// Hidden dimension (embedding/output projection size).
    fn hidden_dim(&self) -> usize;

    /// Name of this backend instance (architecture + model ID).
    fn name(&self) -> &str;
}
