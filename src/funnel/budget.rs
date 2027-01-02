//! The time one question may take, from the request to the chosen documents.

use std::time::{Duration, Instant};

use super::judge::JUDGE_TIMEOUT;
use super::understand::UNDERSTAND_TIMEOUT;
use super::{Degraded, Stage};

/// A stage that gets less than this is not started: it could only fail.
const MIN_STAGE: Duration = Duration::from_millis(100);

#[derive(Debug, Clone, Copy)]
pub struct Budget {
    started: Instant,
    total: Duration,
    /// Beyond `total`, for reading the documents of the result.
    margin: Duration,
}

/// Part of `whole` that is not for the funnel.
fn margin(whole: Duration) -> Duration {
    (whole / 10).max(Duration::from_secs(2)).min(whole / 2)
}

impl Budget {
    /// The clock starts here.
    pub fn new(total: Duration) -> Self {
        Self {
            started: Instant::now(),
            total,
            margin: margin(total),
        }
    }

    /// The budget of a request that is cut off after `timeout`. What the funnel leaves is for
    /// reading the request and the rows of the response.
    pub fn within_request(timeout: Duration) -> Self {
        let margin = margin(timeout);
        Self {
            margin,
            ..Self::new(timeout - margin)
        }
    }

    pub fn total(&self) -> Duration {
        self.total
    }

    pub fn left(&self) -> Duration {
        self.total.saturating_sub(self.started.elapsed())
    }

    /// The time for a stage whose own limit is `own`. `None`: too little is left to start it.
    pub fn stage(&self, own: Duration) -> Option<Duration> {
        let time = own.min(self.left());
        (time >= MIN_STAGE).then_some(time)
    }

    /// The own limit of a stage: `own`, or one `share`th of a budget so large that this is
    /// more. Who gives a question an hour does not want to lose a signal after half a minute.
    pub fn stretch(&self, own: Duration, share: u32) -> Duration {
        own.max(self.total / share)
    }

    /// The time for reading the result once the documents are chosen. It ends before the request
    /// does, so that a read that hangs still gives an answer that says so.
    pub fn result(&self) -> Duration {
        (self.total + self.margin * 3 / 4).saturating_sub(self.started.elapsed())
    }

    // The calls to models. Each limit holds up to the default budget of 90 s and is a fixed share of
    // a larger one. The later stages wait for the first two, so a small budget cuts those as well.

    pub fn understanding(&self) -> Option<Duration> {
        let own = self.stretch(UNDERSTAND_TIMEOUT, 6);
        self.stage(own.min(self.total / 4))
    }

    /// Half of any budget: 45 s of the default one.
    pub fn scoring(&self) -> Option<Duration> {
        self.stage(self.total / 2)
    }

    pub fn judging(&self) -> Option<Duration> {
        self.stage(self.stretch(JUDGE_TIMEOUT, 3))
    }

    /// The scoring of the extra round, which comes on top of a full one.
    pub fn scoring_again(&self) -> Option<Duration> {
        self.stage(self.stretch(Duration::from_secs(15), 6))
    }
}

/// What a response says about a part of the funnel that was not started.
pub fn skipped(stage: Stage, what: &str) -> Degraded {
    Degraded {
        stage,
        reason: format!("{what} was skipped: the time budget is used up"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stage_gets_its_own_limit_or_what_is_left() {
        let budget = Budget::new(Duration::from_secs(60));
        let own = Duration::from_secs(5);
        assert_eq!(budget.stage(own), Some(own));
        assert!(budget.stage(Duration::from_secs(90)).unwrap() <= Duration::from_secs(60));
        let spent = Budget::new(Duration::ZERO);
        assert_eq!(spent.stage(own), None);
        assert_eq!(spent.left(), Duration::ZERO);
    }

    #[test]
    fn a_request_keeps_time_for_its_response() {
        let of = |ms| Budget::within_request(Duration::from_millis(ms)).total();
        assert_eq!(of(60_000), Duration::from_secs(54));
        assert_eq!(of(10_000), Duration::from_secs(8));
        assert_eq!(of(1_000), Duration::from_millis(500));
        let result = Budget::within_request(Duration::from_secs(60)).result();
        assert!(result > Duration::from_secs(54) && result < Duration::from_secs(59));
    }

    #[test]
    fn a_large_budget_stretches_the_limits_of_the_models() {
        let of = |s| {
            let budget = Budget::new(Duration::from_secs(s));
            [
                budget.understanding(),
                budget.scoring(),
                budget.judging(),
                budget.scoring_again(),
            ]
            .map(|time| time.expect("time is left").as_secs())
        };
        assert_eq!(
            of(40),
            [10, 20, 30, 15],
            "a small one keeps time for the judge"
        );
        assert_eq!(of(90), [15, 45, 30, 15]);
        assert_eq!(of(600), [100, 300, 200, 100]);
    }

    #[test]
    fn a_large_budget_stretches_the_limit_of_a_scan() {
        let own = Duration::from_secs(30);
        let of = |s| Budget::new(Duration::from_secs(s)).stretch(own, 3);
        assert_eq!(of(10), own);
        assert_eq!(of(90), own);
        assert_eq!(of(3_600), Duration::from_secs(1_200));
    }
}
