use std::collections::VecDeque;
use std::future::Future;
use std::path::Path;
use std::pin::Pin;
use std::sync::{Arc, Mutex};

use crate::types::{ArtifactMetadata, QuestionAnswer, QuestionSpec};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArtifactFeedbackDecision {
    Proceed,
    Feedback(String),
}

pub trait QuestionHandler: Send + Sync {
    fn ask(
        &self,
        questions: Vec<QuestionSpec>,
    ) -> Pin<Box<dyn Future<Output = Vec<QuestionAnswer>> + Send + '_>>;
}

pub trait ArtifactFeedbackHandler: Send + Sync {
    fn review(
        &self,
        path: &Path,
        meta: &ArtifactMetadata,
    ) -> Pin<Box<dyn Future<Output = ArtifactFeedbackDecision> + Send + '_>>;
}

pub trait InteractionHandler: QuestionHandler + ArtifactFeedbackHandler {}
impl<T: QuestionHandler + ArtifactFeedbackHandler> InteractionHandler for T {}

pub type SharedInteraction = Arc<dyn InteractionHandler>;

/// Interactive terminal prompt handler for `ask_question` and `artifact_write(request_feedback=true)`.
pub struct InteractiveCliInteraction;

impl QuestionHandler for InteractiveCliInteraction {
    fn ask(
        &self,
        questions: Vec<QuestionSpec>,
    ) -> Pin<Box<dyn Future<Output = Vec<QuestionAnswer>> + Send + '_>> {
        Box::pin(async move {
            use std::io::{BufRead, Write};
            let stdin = std::io::stdin();
            let mut answers = Vec::with_capacity(questions.len());
            for q in questions {
                eprintln!("\n[QUESTION] {}", q.question);
                for (i, opt) in q.options.iter().enumerate() {
                    eprintln!("  {}. {}", i + 1, opt);
                }
                eprintln!("  {}. Other (custom text)", q.options.len() + 1);
                if q.is_multi_select {
                    eprint!("Select numbers (comma-separated) or text: ");
                } else {
                    eprint!("Select option number or text [1]: ");
                }
                let _ = std::io::stderr().flush();
                let mut line = String::new();
                let _ = stdin.lock().read_line(&mut line);
                let trimmed = line.trim();
                let selected = if trimmed.is_empty() {
                    q.options.first().cloned().into_iter().collect()
                } else if q.is_multi_select {
                    trimmed
                        .split(',')
                        .filter_map(|tok| {
                            let t = tok.trim();
                            if let Ok(idx) = t.parse::<usize>()
                                && idx >= 1
                                && idx <= q.options.len()
                            {
                                return Some(q.options[idx - 1].clone());
                            }
                            if t.is_empty() {
                                None
                            } else {
                                Some(t.to_owned())
                            }
                        })
                        .collect()
                } else if let Ok(idx) = trimmed.parse::<usize>()
                    && idx >= 1
                    && idx <= q.options.len()
                {
                    vec![q.options[idx - 1].clone()]
                } else {
                    vec![trimmed.to_owned()]
                };
                answers.push(QuestionAnswer {
                    question: q.question,
                    selected,
                });
            }
            answers
        })
    }
}

impl ArtifactFeedbackHandler for InteractiveCliInteraction {
    fn review(
        &self,
        path: &Path,
        meta: &ArtifactMetadata,
    ) -> Pin<Box<dyn Future<Output = ArtifactFeedbackDecision> + Send + '_>> {
        let path_disp = path.display().to_string();
        let summary = meta.summary.clone();
        Box::pin(async move {
            use std::io::{BufRead, Write};
            eprintln!("\n[ARTIFACT REVIEW] {path_disp}");
            eprintln!("  Summary: {summary}");
            eprint!("  Press Enter / 'y' to proceed, or type feedback: ");
            let _ = std::io::stderr().flush();
            let mut line = String::new();
            let _ = std::io::stdin().lock().read_line(&mut line);
            let trimmed = line.trim();
            if trimmed.is_empty()
                || trimmed.eq_ignore_ascii_case("y")
                || trimmed.eq_ignore_ascii_case("proceed")
            {
                ArtifactFeedbackDecision::Proceed
            } else {
                ArtifactFeedbackDecision::Feedback(trimmed.to_owned())
            }
        })
    }
}

/// Non-interactive default handler choosing the first/recommended option and auto-proceeding.
pub struct HeadlessInteraction;

impl QuestionHandler for HeadlessInteraction {
    fn ask(
        &self,
        questions: Vec<QuestionSpec>,
    ) -> Pin<Box<dyn Future<Output = Vec<QuestionAnswer>> + Send + '_>> {
        Box::pin(async move {
            questions
                .into_iter()
                .map(|q| QuestionAnswer {
                    question: q.question,
                    selected: q.options.first().cloned().into_iter().collect(),
                })
                .collect()
        })
    }
}

impl ArtifactFeedbackHandler for HeadlessInteraction {
    fn review(
        &self,
        _path: &Path,
        _meta: &ArtifactMetadata,
    ) -> Pin<Box<dyn Future<Output = ArtifactFeedbackDecision> + Send + '_>> {
        Box::pin(async { ArtifactFeedbackDecision::Proceed })
    }
}

/// Scripted handler for deterministic integration tests.
pub struct ScriptedTestInteraction {
    pub answers: Mutex<VecDeque<Vec<QuestionAnswer>>>,
    pub reviews: Mutex<VecDeque<ArtifactFeedbackDecision>>,
}

impl ScriptedTestInteraction {
    #[must_use]
    pub fn new(answers: Vec<Vec<QuestionAnswer>>, reviews: Vec<ArtifactFeedbackDecision>) -> Self {
        Self {
            answers: Mutex::new(answers.into()),
            reviews: Mutex::new(reviews.into()),
        }
    }
}

impl QuestionHandler for ScriptedTestInteraction {
    fn ask(
        &self,
        questions: Vec<QuestionSpec>,
    ) -> Pin<Box<dyn Future<Output = Vec<QuestionAnswer>> + Send + '_>> {
        let scripted = self
            .answers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .pop_front();
        Box::pin(async move {
            scripted.unwrap_or_else(|| {
                questions
                    .into_iter()
                    .map(|q| QuestionAnswer {
                        question: q.question,
                        selected: q.options.first().cloned().into_iter().collect(),
                    })
                    .collect()
            })
        })
    }
}

impl ArtifactFeedbackHandler for ScriptedTestInteraction {
    fn review(
        &self,
        _path: &Path,
        _meta: &ArtifactMetadata,
    ) -> Pin<Box<dyn Future<Output = ArtifactFeedbackDecision> + Send + '_>> {
        let decision = self
            .reviews
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .pop_front()
            .unwrap_or(ArtifactFeedbackDecision::Proceed);
        Box::pin(async move { decision })
    }
}
