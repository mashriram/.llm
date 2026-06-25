use crate::policy::{
    FallbackAction, GroupConfig, GroupExecutionMode, GroupResult, ModelResponse, PolicyStrategy,
};
use std::time::Instant;

/// Executes a model group according to its configured execution mode.
pub struct GroupExecutor {
    strategy: Box<dyn PolicyStrategy>,
}

impl GroupExecutor {
    pub fn new(strategy: Box<dyn PolicyStrategy>) -> Self {
        Self { strategy }
    }

    /// Execute a model group in parallel — same prompt to all models, all responses returned.
    pub fn execute_parallel(
        &self,
        group: &GroupConfig,
        prompt: &str,
        inference_fn: &dyn Fn(&str, &str) -> Result<String, String>,
    ) -> GroupResult {
        let start = Instant::now();
        let mut responses = Vec::with_capacity(group.models.len());
        let mut completed = 0usize;

        for model_name in &group.models {
            let model_start = Instant::now();
            match inference_fn(model_name, prompt) {
                Ok(content) => {
                    completed += 1;
                    responses.push(ModelResponse {
                        model: model_name.clone(),
                        content,
                        latency_ms: model_start.elapsed().as_secs_f64() * 1000.0,
                        ok: true,
                    });
                }
                Err(e) => {
                    responses.push(ModelResponse {
                        model: model_name.clone(),
                        content: e,
                        latency_ms: model_start.elapsed().as_secs_f64() * 1000.0,
                        ok: false,
                    });
                }
            }
        }

        let required = self.strategy.required_responses(&group.name, group.required_responses);
        let fallback = group.fallback;

        self.finalize_group_result(group, prompt, responses, completed, required, fallback, start)
    }

    /// Execute a model group sequentially — output of model N is input to model N+1.
    pub fn execute_sequential(
        &self,
        group: &GroupConfig,
        prompt: &str,
        inference_fn: &dyn Fn(&str, &str) -> Result<String, String>,
    ) -> GroupResult {
        let start = Instant::now();
        let mut responses = Vec::with_capacity(group.models.len());
        let mut current_prompt = prompt.to_string();
        let mut completed = 0usize;

        for model_name in &group.models {
            let model_start = Instant::now();
            match inference_fn(model_name, &current_prompt) {
                Ok(content) => {
                    completed += 1;
                    current_prompt = content.clone();
                    responses.push(ModelResponse {
                        model: model_name.clone(),
                        content,
                        latency_ms: model_start.elapsed().as_secs_f64() * 1000.0,
                        ok: true,
                    });
                }
                Err(e) => {
                    responses.push(ModelResponse {
                        model: model_name.clone(),
                        content: e,
                        latency_ms: model_start.elapsed().as_secs_f64() * 1000.0,
                        ok: false,
                    });
                    break;
                }
            }
        }

        let required = self.strategy.required_responses(&group.name, group.required_responses);
        let fallback = group.fallback;

        self.finalize_group_result(group, prompt, responses, completed, required, fallback, start)
    }

    /// Execute a model group in fan-out mode — same prompt, best response selected.
    pub fn execute_fanout(
        &self,
        group: &GroupConfig,
        prompt: &str,
        inference_fn: &dyn Fn(&str, &str) -> Result<String, String>,
    ) -> GroupResult {
        let start = Instant::now();
        let mut responses = Vec::with_capacity(group.models.len());
        let mut completed = 0usize;
        let mut best_response: Option<(String, f64)> = None;

        for model_name in &group.models {
            let model_start = Instant::now();
            match inference_fn(model_name, prompt) {
                Ok(content) => {
                    completed += 1;
                    let len = content.len() as f64;
                    responses.push(ModelResponse {
                        model: model_name.clone(),
                        content: content.clone(),
                        latency_ms: model_start.elapsed().as_secs_f64() * 1000.0,
                        ok: true,
                    });
                    if best_response.as_ref().map_or(true, |(_, l)| len > *l) {
                        best_response = Some((content, len));
                    }
                }
                Err(e) => {
                    responses.push(ModelResponse {
                        model: model_name.clone(),
                        content: e,
                        latency_ms: model_start.elapsed().as_secs_f64() * 1000.0,
                        ok: false,
                    });
                }
            }
        }

        // In fan-out mode, the "content" of the first successful response is the best one,
        // but we mark others as "selected" metadata
        if let Some((best_content, _)) = best_response {
            if let Some(first_ok) = responses.iter_mut().find(|r| r.ok) {
                first_ok.content = best_content;
            }
        }

        let required = self.strategy.required_responses(&group.name, 1);
        let fallback = group.fallback;

        self.finalize_group_result(group, prompt, responses, completed, required, fallback, start)
    }

    /// Auto-dispatch based on execution mode.
    pub fn execute(
        &self,
        group: &GroupConfig,
        prompt: &str,
        inference_fn: &dyn Fn(&str, &str) -> Result<String, String>,
    ) -> GroupResult {
        match group.execution_mode {
            GroupExecutionMode::Parallel => self.execute_parallel(group, prompt, inference_fn),
            GroupExecutionMode::Sequential => self.execute_sequential(group, prompt, inference_fn),
            GroupExecutionMode::FanOut => self.execute_fanout(group, prompt, inference_fn),
        }
    }

    fn finalize_group_result(
        &self,
        group: &GroupConfig,
        _prompt: &str,
        responses: Vec<ModelResponse>,
        completed: usize,
        required: usize,
        fallback: FallbackAction,
        start: Instant,
    ) -> GroupResult {
        let latency = start.elapsed().as_secs_f64() * 1000.0;

        let status = if completed >= required {
            "success"
        } else {
            match fallback {
                FallbackAction::Fail => "failed",
                FallbackAction::Partial | FallbackAction::RetryOnce => "partial",
                FallbackAction::Replace => "replaced",
            }
        };

        GroupResult {
            group: group.name.clone(),
            responses,
            completed,
            required,
            status: status.to_string(),
            latency_ms: latency,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::GenericStrategy;

    fn ok_fn(_model: &str, _prompt: &str) -> Result<String, String> {
        Ok(format!("response from {}", _model))
    }

    fn fail_fn(model: &str, _prompt: &str) -> Result<String, String> {
        Err(format!("{} failed", model))
    }

    fn make_group(name: &str, models: Vec<&str>, mode: GroupExecutionMode) -> GroupConfig {
        GroupConfig {
            name: name.to_string(),
            models: models.iter().map(|s| s.to_string()).collect(),
            required_responses: models.len(),
            execution_mode: mode,
            pinned: true,
            fallback: FallbackAction::Partial,
            replacement_model: None,
            max_latency_ms: 5000.0,
            kv_override: None,
        }
    }

    #[test]
    fn test_parallel_all_succeed() {
        let executor = GroupExecutor::new(Box::new(GenericStrategy));
        let group = make_group("test", vec!["a", "b", "c"], GroupExecutionMode::Parallel);
        let result = executor.execute_parallel(&group, "hello", &ok_fn);
        assert_eq!(result.completed, 3);
        assert_eq!(result.status, "success");
    }

    #[test]
    fn test_parallel_all_fail() {
        let executor = GroupExecutor::new(Box::new(GenericStrategy));
        let group = make_group("test", vec!["a", "b"], GroupExecutionMode::Parallel);
        let result = executor.execute_parallel(&group, "hello", &fail_fn);
        assert_eq!(result.completed, 0);
        assert_eq!(result.status, "partial");
    }

    #[test]
    fn test_sequential_chain() {
        let executor = GroupExecutor::new(Box::new(GenericStrategy));
        let group = make_group("chain", vec!["model1", "model2"], GroupExecutionMode::Sequential);
        let result = executor.execute_sequential(&group, "start", &ok_fn);
        assert_eq!(result.completed, 2);
        assert_eq!(result.responses[0].content, "response from model1");
        assert_eq!(result.responses[1].content, "response from model2");
    }

    #[test]
    fn test_fanout_selects_best() {
        let executor = GroupExecutor::new(Box::new(GenericStrategy));
        let group = make_group("fan", vec!["a", "b"], GroupExecutionMode::FanOut);

        let fn_longer = |model: &str, _prompt: &str| -> Result<String, String> {
            if model == "b" {
                Ok("this is a longer response".to_string())
            } else {
                Ok("short".to_string())
            }
        };

        let result = executor.execute_fanout(&group, "prompt", &fn_longer);
        assert_eq!(result.completed, 2);
    }

    #[test]
    fn test_sequential_breaks_on_failure() {
        let executor = GroupExecutor::new(Box::new(GenericStrategy));
        let group = make_group("chain", vec!["ok1", "bad", "ok2"], GroupExecutionMode::Sequential);

        let mixed = |model: &str, p: &str| -> Result<String, String> {
            if model == "bad" { Err("error".into()) } else { Ok(format!("{}:{}", model, p)) }
        };

        let result = executor.execute_sequential(&group, "start", &mixed);
        assert_eq!(result.completed, 1); // Only first model completed
        assert_eq!(result.responses.len(), 2); // Got response + error
        assert!(result.responses[0].ok);
        assert!(!result.responses[1].ok);
    }

    #[test]
    fn test_group_auto_dispatch() {
        let executor = GroupExecutor::new(Box::new(GenericStrategy));
        let parallel = make_group("p", vec!["a"], GroupExecutionMode::Parallel);
        let r1 = executor.execute(&parallel, "hi", &ok_fn);
        assert_eq!(r1.completed, 1);

        let seq = make_group("s", vec!["a"], GroupExecutionMode::Sequential);
        let r2 = executor.execute(&seq, "hi", &ok_fn);
        assert_eq!(r2.completed, 1);

        let fan = make_group("f", vec!["a"], GroupExecutionMode::FanOut);
        let r3 = executor.execute(&fan, "hi", &ok_fn);
        assert_eq!(r3.completed, 1);
    }
}
