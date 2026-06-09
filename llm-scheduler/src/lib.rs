use std::collections::VecDeque;
use rand::Rng;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RequestState {
    Prefill { chunk_offset: usize },
    Decode,
    Finished,
}

#[derive(Debug, Clone)]
pub struct Request {
    pub id: u64,
    pub tokens: Vec<u32>,
    pub max_new_tokens: usize,
    pub state: RequestState,
    pub generated_count: usize,
}

pub struct ContinuousBatcher {
    pub active_requests: Vec<Request>,
    pub pending_queue: VecDeque<Request>,
    pub max_batch_size: usize,
    pub prefill_chunk_size: usize,
}

impl ContinuousBatcher {
    pub fn new(max_batch_size: usize, prefill_chunk_size: usize) -> Self {
        Self {
            active_requests: Vec::new(),
            pending_queue: VecDeque::new(),
            max_batch_size,
            prefill_chunk_size,
        }
    }

    pub fn add_request(&mut self, req: Request) {
        self.pending_queue.push_back(req);
    }

    /// Progresses the execution queue by one token step.
    /// Admits new requests at token boundaries and interleaves chunked prefills.
    pub fn step_iteration(&mut self) -> Vec<(u64, u32)> {
        let mut outputs = Vec::new();

        // 1. Evict completed requests first
        self.active_requests.retain(|req| match req.state {
            RequestState::Finished => false,
            _ => true,
        });

        // 2. Admit pending requests up to max batch size
        while self.active_requests.len() < self.max_batch_size {
            if let Some(mut req) = self.pending_queue.pop_front() {
                req.state = RequestState::Prefill { chunk_offset: 0 };
                self.active_requests.push(req);
            } else {
                break;
            }
        }

        // 3. Process iteration
        for req in &mut self.active_requests {
            match req.state {
                RequestState::Prefill { chunk_offset } => {
                    let total_tokens = req.tokens.len();
                    let end = std::cmp::min(chunk_offset + self.prefill_chunk_size, total_tokens);
                    
                    // Process chunk: [chunk_offset..end]
                    // (Interleaves with decode of other requests!)
                    let _processed_tokens = end - chunk_offset;

                    if end >= total_tokens {
                        // Prefill finished, transition to Decode mode
                        req.state = RequestState::Decode;
                    } else {
                        // Save chunk offset for next step
                        req.state = RequestState::Prefill { chunk_offset: end };
                    }
                    
                    // Generate first token of prefill
                    let first_gen = 42; // mock token
                    outputs.push((req.id, first_gen));
                }
                RequestState::Decode => {
                    // Autoregressive decode iteration
                    let next_token = rand::thread_rng().gen_range(100..20000);
                    req.tokens.push(next_token);
                    req.generated_count += 1;

                    outputs.push((req.id, next_token));

                    if req.generated_count >= req.max_new_tokens {
                        req.state = RequestState::Finished;
                    }
                }
                RequestState::Finished => {}
            }
        }

        outputs
    }
}

// 2. Speculative Decoding Control Loop
// Draft model generates candidate tokens, Target model validates in parallel
pub struct SpeculativeOrchestrator {
    pub candidate_count: usize,
}

impl SpeculativeOrchestrator {
    pub fn new(candidate_count: usize) -> Self {
        Self { candidate_count }
    }

    /// Evaluates speculative decoding step.
    /// Returns the verified token count accepted in this forward pass.
    pub fn verify_speculative_step(
        &self,
        draft_logits_fn: impl Fn(usize) -> u32,
        target_verify_fn: impl Fn(&[u32]) -> usize,
    ) -> (Vec<u32>, usize) {
        // 1. Draft model generates K candidate tokens
        let mut candidates = Vec::new();
        for i in 0..self.candidate_count {
            candidates.push(draft_logits_fn(i));
        }

        // 2. Target model evaluates all K candidates in parallel in a single forward pass
        // Returns the number of accepted tokens (up to self.candidate_count)
        let accepted_count = target_verify_fn(&candidates);

        (candidates, accepted_count)
    }
}
