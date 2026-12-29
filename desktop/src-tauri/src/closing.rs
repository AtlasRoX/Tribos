//! Whether closing the window has to ask first: while an answer is being written, closing loses it.

use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

/// Holding Alt+F4 repeats the request. Only one that comes later than this is a second wish to close.
const REPEAT: Duration = Duration::from_secs(2);

#[derive(Default)]
struct Inner {
    answering: bool,
    asked: Option<Instant>,
}

#[derive(Default)]
pub struct Closing(Mutex<Inner>);

impl Closing {
    /// The page reports when an answer starts and ends, and again when the user chose not to close.
    pub fn set_answering(&self, answering: bool) {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) = Inner { answering, asked: None };
    }

    /// True when the page has to ask. A page that hangs cannot ask, so a second request closes the window.
    pub fn must_ask(&self, now: Instant) -> bool {
        let mut inner = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if !inner.answering {
            return false;
        }
        let first = *inner.asked.get_or_insert(now);
        now.duration_since(first) < REPEAT
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closes_at_once_without_an_answer() {
        assert!(!Closing::default().must_ask(Instant::now()));
    }

    #[test]
    fn asks_once_and_a_later_request_closes() {
        let (closing, start) = (Closing::default(), Instant::now());
        closing.set_answering(true);
        assert!(closing.must_ask(start));
        assert!(closing.must_ask(start + Duration::from_millis(500)));
        assert!(!closing.must_ask(start + Duration::from_secs(3)));
    }

    #[test]
    fn asks_again_after_the_user_stayed() {
        let (closing, start) = (Closing::default(), Instant::now());
        closing.set_answering(true);
        assert!(closing.must_ask(start));
        closing.set_answering(true);
        assert!(closing.must_ask(start + Duration::from_secs(60)));
        closing.set_answering(false);
        assert!(!closing.must_ask(start + Duration::from_secs(61)));
    }
}
