use crate::policy::PolicyStrategy;
use std::collections::VecDeque;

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
    pub model_name: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScheduledWork {
    Prefill {
        request_id: u64,
        token_start: usize,
        token_end: usize,
    },
    Decode {
        request_id: u64,
        position: usize,
        last_token: u32,
    },
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SchedulerStats {
    pub active_requests: usize,
    pub pending_requests: usize,
    pub finished_requests: usize,
    pub total_prefill_tokens: usize,
    pub total_decode_tokens: usize,
}

/// VRAM-aware continuous batching scheduler.
///
/// Integrates with the policy engine for eviction decisions and
/// supports model-level routing.
pub struct ContinuousBatcher {
    pub active_requests: Vec<Request>,
    pub pending_queue: VecDeque<Request>,
    pub max_batch_size: usize,
    pub prefill_chunk_size: usize,
    strategy: Option<Box<dyn PolicyStrategy>>,
    finished_requests: usize,
    total_prefill_tokens: usize,
    total_decode_tokens: usize,
}

impl ContinuousBatcher {
    pub fn new(max_batch_size: usize, prefill_chunk_size: usize) -> Self {
        Self {
            active_requests: Vec::new(),
            pending_queue: VecDeque::new(),
            max_batch_size: max_batch_size.max(1),
            prefill_chunk_size: prefill_chunk_size.max(1),
            strategy: None,
            finished_requests: 0,
            total_prefill_tokens: 0,
            total_decode_tokens: 0,
        }
    }

    pub fn with_strategy(mut self, strategy: Box<dyn PolicyStrategy>) -> Self {
        self.strategy = Some(strategy);
        self
    }

    pub fn add_request(&mut self, mut req: Request) {
        req.state = RequestState::Prefill { chunk_offset: 0 };
        req.generated_count = 0;
        self.pending_queue.push_back(req);
    }

    pub fn is_idle(&self) -> bool {
        self.active_requests.is_empty() && self.pending_queue.is_empty()
    }

    pub fn stats(&self) -> SchedulerStats {
        SchedulerStats {
            active_requests: self.active_requests.len(),
            pending_requests: self.pending_queue.len(),
            finished_requests: self.finished_requests,
            total_prefill_tokens: self.total_prefill_tokens,
            total_decode_tokens: self.total_decode_tokens,
        }
    }

    pub fn active_model_names(&self) -> Vec<String> {
        self.active_requests.iter().map(|r| r.model_name.clone()).collect()
    }

    /// Progresses the queue by one token-boundary serving iteration.
    pub fn step_iteration(&mut self) -> Vec<ScheduledWork> {
        self.evict_finished();
        self.admit_pending();

        let mut work = Vec::with_capacity(self.active_requests.len());
        for req in &mut self.active_requests {
            match req.state {
                RequestState::Prefill { chunk_offset } => {
                    let total_tokens = req.tokens.len();
                    if total_tokens == 0 {
                        req.state = RequestState::Decode;
                        work.push(ScheduledWork::Decode {
                            request_id: req.id,
                            position: 0,
                            last_token: 0,
                        });
                        continue;
                    }

                    let end = (chunk_offset + self.prefill_chunk_size).min(total_tokens);
                    self.total_prefill_tokens += end - chunk_offset;
                    work.push(ScheduledWork::Prefill {
                        request_id: req.id,
                        token_start: chunk_offset,
                        token_end: end,
                    });

                    if end >= total_tokens {
                        req.state = RequestState::Decode;
                    } else {
                        req.state = RequestState::Prefill { chunk_offset: end };
                    }
                }
                RequestState::Decode => {
                    if req.generated_count >= req.max_new_tokens {
                        req.state = RequestState::Finished;
                        continue;
                    }

                    let position = req.tokens.len().saturating_sub(1);
                    let last_token = *req.tokens.last().unwrap_or(&0);
                    work.push(ScheduledWork::Decode {
                        request_id: req.id,
                        position,
                        last_token,
                    });
                }
                RequestState::Finished => {}
            }
        }

        work
    }

    pub fn complete_decode(&mut self, request_id: u64, token: u32, eos: bool) -> bool {
        if let Some(req) = self
            .active_requests
            .iter_mut()
            .find(|req| req.id == request_id)
        {
            if req.state != RequestState::Decode {
                return false;
            }

            req.tokens.push(token);
            req.generated_count += 1;
            self.total_decode_tokens += 1;

            if eos || req.generated_count >= req.max_new_tokens {
                req.state = RequestState::Finished;
            }
            true
        } else {
            false
        }
    }

    fn evict_finished(&mut self) {
        let before = self.active_requests.len();
        self.active_requests
            .retain(|req| req.state != RequestState::Finished);
        self.finished_requests += before - self.active_requests.len();
    }

    fn admit_pending(&mut self) {
        while self.active_requests.len() < self.max_batch_size {
            let Some(req) = self.pending_queue.pop_front() else {
                break;
            };
            self.active_requests.push(req);
        }
    }
}

/// Speculative decoding orchestrator.
pub struct SpeculativeOrchestrator {
    pub candidate_count: usize,
}

impl SpeculativeOrchestrator {
    pub fn new(candidate_count: usize) -> Self {
        Self {
            candidate_count: candidate_count.max(1),
        }
    }

    /// Returns draft candidates and the target-verified accepted prefix length.
    pub fn verify_speculative_step(
        &self,
        draft_logits_fn: impl Fn(usize) -> u32,
        target_verify_fn: impl Fn(&[u32]) -> usize,
    ) -> (Vec<u32>, usize) {
        let candidates: Vec<u32> = (0..self.candidate_count).map(draft_logits_fn).collect();
        let accepted_count = target_verify_fn(&candidates).min(candidates.len());
        (candidates, accepted_count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(id: u64, tokens: Vec<u32>, max_new_tokens: usize) -> Request {
        Request {
            id,
            tokens,
            max_new_tokens,
            state: RequestState::Finished,
            generated_count: 99,
            model_name: "default".to_string(),
        }
    }

    #[test]
    fn continuous_batcher_emits_prefill_then_decode_work() {
        let mut batcher = ContinuousBatcher::new(2, 4);
        batcher.add_request(request(101, vec![1, 2, 3, 4, 5, 6], 2));

        let out1 = batcher.step_iteration();
        assert_eq!(
            out1,
            vec![ScheduledWork::Prefill {
                request_id: 101,
                token_start: 0,
                token_end: 4,
            }]
        );

        let out2 = batcher.step_iteration();
        assert_eq!(
            out2,
            vec![ScheduledWork::Prefill {
                request_id: 101,
                token_start: 4,
                token_end: 6,
            }]
        );

        let out3 = batcher.step_iteration();
        assert_eq!(
            out3,
            vec![ScheduledWork::Decode {
                request_id: 101,
                position: 5,
                last_token: 6,
            }]
        );
        assert!(batcher.complete_decode(101, 42, false));
        assert!(batcher.complete_decode(101, 43, false));

        let out4 = batcher.step_iteration();
        assert!(out4.is_empty());
        assert!(batcher.is_idle());
        assert_eq!(batcher.stats().total_prefill_tokens, 6);
        assert_eq!(batcher.stats().total_decode_tokens, 2);
    }

    #[test]
    fn batcher_with_model_name() {
        let mut b = ContinuousBatcher::new(2, 8);
        let mut req = request(1, vec![10], 1);
        req.model_name = "gemma-4".to_string();
        b.add_request(req);
        b.step_iteration();
        assert_eq!(b.active_model_names(), vec!["gemma-4"]);
    }

    #[test]
    fn continuous_batcher_admits_pending_after_finish() {
        let mut batcher = ContinuousBatcher::new(1, 8);
        batcher.add_request(request(1, vec![10], 1));
        batcher.add_request(request(2, vec![20], 1));

        assert_eq!(batcher.step_iteration().len(), 1);
        assert_eq!(batcher.step_iteration().len(), 1);
        assert!(batcher.complete_decode(1, 11, true));

        let work = batcher.step_iteration();
        assert_eq!(
            work,
            vec![ScheduledWork::Prefill {
                request_id: 2,
                token_start: 0,
                token_end: 1,
            }]
        );
    }

    #[test]
    fn speculative_orchestrator_clamps_accept_count() {
        let orchestrator = SpeculativeOrchestrator::new(3);
        let draft_fn = |idx| idx as u32 + 10;
        let target_fn = |_candidates: &[u32]| 99;

        let (candidates, accepted) = orchestrator.verify_speculative_step(draft_fn, target_fn);
        assert_eq!(candidates, vec![10, 11, 12]);
        assert_eq!(accepted, 3);
    }

    #[test]
    fn batcher_zero_length_prompt() {
        let mut b = ContinuousBatcher::new(2, 4);
        b.add_request(request(1, vec![], 2));
        let work = b.step_iteration();
        assert_eq!(
            work,
            vec![ScheduledWork::Decode {
                request_id: 1,
                position: 0,
                last_token: 0,
            }]
        );
    }

    #[test]
    fn batcher_multi_request_drain() {
        let mut b = ContinuousBatcher::new(2, 8);
        for i in 0..5 {
            b.add_request(request(i, vec![1, 2], 1));
        }
        let w1 = b.step_iteration();
        assert_eq!(w1.len(), 2);
        let w2 = b.step_iteration();
        assert_eq!(w2.len(), 2);
        assert!(b.complete_decode(0, 10, true));
        assert!(b.complete_decode(1, 11, true));
        let w3 = b.step_iteration();
        assert_eq!(w3.len(), 2);
    }

    #[test]
    fn batcher_stats_accuracy() {
        let mut b = ContinuousBatcher::new(2, 3);
        b.add_request(request(1, vec![1, 2, 3, 4], 2));
        b.step_iteration();
        b.step_iteration();
        b.step_iteration();
        b.complete_decode(1, 50, false);
        b.complete_decode(1, 51, true);
        b.step_iteration();
        let stats = b.stats();
        assert_eq!(stats.total_prefill_tokens, 4);
        assert_eq!(stats.total_decode_tokens, 2);
        assert_eq!(stats.finished_requests, 1);
    }
}
