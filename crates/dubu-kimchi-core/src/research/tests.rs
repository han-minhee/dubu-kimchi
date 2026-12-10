use super::*;
use crate::runtime::interaction::ScriptedTestInteraction;
use crate::types::QuestionAnswer;
use std::sync::{Arc, Mutex};

struct Fixture {
    queries: Mutex<Vec<String>>,
    bad_citation: bool,
    unreadable: bool,
    crowded_first_query: bool,
}

impl Services for Fixture {
    async fn preflight(&self) -> Result<()> {
        Ok(())
    }
    async fn model(
        &self,
        instruction: &str,
        input: Value,
        window_tokens: Option<usize>,
    ) -> Result<String> {
        Ok(match instruction {
            PLAN => json!(["original question"]),
            GAPS if input["queries"].as_array().unwrap().len()==1=>json!(["contradictory finding"]),
            GAPS => json!([]),
            REVIEW => {
                let window = window_tokens.expect("evidence review window");
                if window == 1536 {
                    assert_eq!(input["previous_review"]["findings"][0]["text"], "Reviewed with 512 tokens.");
                }
                json!({"findings":[{"heading":"Evidence","text":format!("Reviewed with {window} tokens."),"sources":[1]}],"limitations":"Small samples."})
            }
            REPORT => {
                let mut ids=input["sources"].as_array().unwrap().iter().map(|s|s["id"].clone()).collect::<Vec<_>>();
                if self.bad_citation{ids.push(json!(99));}
                json!({"findings":[{"heading":"Comparison","text":"Trials report different outcomes.","sources":ids}],"limitations":"Small samples."})
            }
            _=>panic!("unexpected model request")
        }.to_string())
    }
    async fn search(&self, _: &Url, q: &str) -> Result<Vec<web::ResultLink>> {
        let mut queries = self.queries.lock().unwrap();
        queries.push(q.into());
        let paths = match (queries.len(), self.crowded_first_query) {
            (1, true) => vec!["one", "noise"],
            (1, false) => vec!["one", "one#section", "pdf"],
            _ => vec!["one", "two"],
        };
        Ok(paths
            .into_iter()
            .map(|p| web::ResultLink {
                title: p.into(),
                url: format!("https://example.org/{p}"),
            })
            .collect())
    }
    async fn page(&self, url: Url, _: &str) -> Result<(Url, String)> {
        ensure!(
            !self.unreadable && url.path() != "/pdf",
            "unsupported content type"
        );
        let text = if url.path() == "/one" {
            "Trial one reports an increase."
        } else {
            "Trial two reports a decrease."
        };
        Ok((url, text.into()))
    }
}

fn setup() -> (tempfile::TempDir, ResearchSession, ResearchConfig, Fixture) {
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = Config::default();
    cfg.research.searxng_url = "http://localhost:8888".into();
    let session = ResearchSession::create(dir.path(), "Compare trial outcomes", &cfg).unwrap();
    (
        dir,
        session,
        cfg.research,
        Fixture {
            queries: Mutex::default(),
            bad_citation: false,
            unreadable: false,
            crowded_first_query: false,
        },
    )
}

#[tokio::test]
async fn reviewed_plan_followup_and_saved_report() {
    let (dir, mut session, limits, fixture) = setup();
    let (_tx, rx) = oneshot::channel();
    let review = Arc::new(ScriptedTestInteraction::new(
        vec![vec![QuestionAnswer {
            question: String::new(),
            selected: vec!["edited question".into()],
        }]],
        vec![],
    ));
    let report = session
        .run_with(
            &fixture,
            &limits,
            Duration::from_secs(5),
            Some(review),
            rx,
            |r| {
                if r.status == "review" {
                    assert!(fixture.queries.lock().unwrap().is_empty());
                }
            },
        )
        .await
        .unwrap();
    assert_eq!(
        *fixture.queries.lock().unwrap(),
        ["edited question", "contradictory finding"]
    );
    let restored = SessionSnapshot::load(dir.path(), &session.id)
        .unwrap()
        .research
        .unwrap();
    assert_eq!(restored.sources.len(), 2);
    assert_eq!(
        restored
            .reviews
            .iter()
            .map(|r| r.window_tokens)
            .collect::<Vec<_>>(),
        [512, 1536]
    );
    assert_eq!(restored.reviews[1].notes.findings[0].sources, [1]);
    assert_eq!(restored.plan, ["edited question"]);
    assert_eq!(restored.report.as_deref(), Some(report.as_str()));
    assert_eq!(
        std::fs::read_to_string(session.dir.join("artifacts/research-report.md")).unwrap(),
        report
    );
    assert!(report.contains("[2](<https://example.org/two>)"));
}

#[tokio::test]
async fn first_round_leaves_room_for_followup_evidence() {
    let (_dir, mut session, mut limits, mut fixture) = setup();
    fixture.crowded_first_query = true;
    limits.max_rounds = 2;
    limits.max_queries = 2;
    limits.max_pages = 2;
    let (_tx, rx) = oneshot::channel();
    session
        .run_with(&fixture, &limits, Duration::from_secs(5), None, rx, |_| {})
        .await
        .unwrap();

    assert_eq!(
        session.state.queries,
        ["original question", "contradictory finding"]
    );
    assert_eq!(
        session
            .state
            .sources
            .iter()
            .map(|s| s.url.as_str())
            .collect::<Vec<_>>(),
        ["https://example.org/one", "https://example.org/two"]
    );
}

#[tokio::test]
async fn budget_invalid_citation_and_no_evidence() {
    for (bad, unreadable) in [(false, false), (true, false), (false, true)] {
        let (_dir, mut session, mut limits, mut fixture) = setup();
        limits.max_queries = 1;
        limits.max_pages = 1;
        fixture.bad_citation = bad;
        fixture.unreadable = unreadable;
        let (_tx, rx) = oneshot::channel();
        let report = session
            .run_with(&fixture, &limits, Duration::from_secs(5), None, rx, |_| {})
            .await;
        assert_eq!(fixture.queries.lock().unwrap().len(), 1);
        if bad || unreadable {
            let err = report.unwrap_err().to_string();
            assert!(err.contains(if bad {
                "unknown source ID"
            } else {
                "No readable sources"
            }));
            assert_eq!(session.state.status, "failed");
            assert!(session.state.report.is_none());
        } else {
            assert!(report.is_ok());
            assert_eq!(session.state.sources.len(), 1);
        }
    }
}

#[tokio::test]
async fn cancel_preserves_evidence() {
    let (_dir, mut session, limits, fixture) = setup();
    let (tx, rx) = oneshot::channel();
    let tx = Mutex::new(Some(tx));
    struct WaitAfterPage(Fixture);
    impl Services for WaitAfterPage {
        async fn preflight(&self) -> Result<()> {
            Ok(())
        }
        async fn model(&self, i: &str, v: Value, window: Option<usize>) -> Result<String> {
            self.0.model(i, v, window).await
        }
        async fn search(&self, u: &Url, q: &str) -> Result<Vec<web::ResultLink>> {
            self.0.search(u, q).await
        }
        async fn page(&self, u: Url, q: &str) -> Result<(Url, String)> {
            if u.path() == "/pdf" {
                return std::future::pending().await;
            }
            self.0.page(u, q).await
        }
    }
    let res = session
        .run_with(
            &WaitAfterPage(fixture),
            &limits,
            Duration::from_secs(2),
            None,
            rx,
            |r| {
                if r.status == "reading" {
                    tx.lock().unwrap().take().unwrap().send(()).unwrap();
                }
            },
        )
        .await;
    assert!(res.is_err());
    assert_eq!(session.state.status, "stopped");
    assert_eq!(session.state.sources.len(), 1);
}

#[test]
fn slash_syntax_preserves_question() {
    assert_eq!(
        slash_command("/research   why now?"),
        Some(("why now?", false))
    );
    assert_eq!(
        slash_command("/research --review-plan why now?"),
        Some(("why now?", true))
    );
    assert_eq!(slash_command("/researcher"), None);
}
