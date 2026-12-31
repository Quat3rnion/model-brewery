use crate::protocol::{SessionState, now_ms};
use std::{
    future::Future,
    sync::{Arc, Mutex},
    time::Duration,
};
use tokio::sync::{Notify, watch};
use tokio::time::Instant;

struct LeaseInner {
    ttl: Duration,
    expires_at: Instant,
    expires_at_ms: u64,
    cancelled: bool,
}

/// Thread-safe lease timer renewed by session heartbeats.
#[derive(Clone)]
pub struct SessionLease {
    inner: Arc<Mutex<LeaseInner>>,
    notify: Arc<Notify>,
}

impl SessionLease {
    pub fn new(ttl: Duration) -> Self {
        let now = Instant::now();
        let expires_at = now + ttl;
        let expires_at_ms = now_ms().saturating_add(ttl.as_millis() as u64);
        Self {
            inner: Arc::new(Mutex::new(LeaseInner {
                ttl,
                expires_at,
                expires_at_ms,
                cancelled: false,
            })),
            notify: Arc::new(Notify::new()),
        }
    }

    pub fn ttl_secs(&self) -> u64 {
        self.inner.lock().unwrap().ttl.as_secs()
    }

    pub fn expires_at_ms(&self) -> u64 {
        self.inner.lock().unwrap().expires_at_ms
    }

    pub fn renew(&self) -> u64 {
        let mut guard = self.inner.lock().unwrap();
        if guard.cancelled {
            return guard.expires_at_ms;
        }
        guard.expires_at = Instant::now() + guard.ttl;
        guard.expires_at_ms = now_ms().saturating_add(guard.ttl.as_millis() as u64);
        let exp = guard.expires_at_ms;
        drop(guard);
        self.notify.notify_waiters();
        exp
    }

    pub fn cancel(&self) {
        let mut guard = self.inner.lock().unwrap();
        guard.cancelled = true;
        drop(guard);
        self.notify.notify_waiters();
    }

    fn snapshot(&self) -> (Instant, bool) {
        let guard = self.inner.lock().unwrap();
        (guard.expires_at, guard.cancelled)
    }
}

/// Spawn a dead-man's-switch task that calls `on_trigger(SessionState::Expired)`
/// when the lease expires without renewal, or `on_trigger(SessionState::Closed)`
/// when `shutdown_rx` becomes `true`.
pub fn spawn_watchdog<F, Fut>(
    lease: SessionLease,
    mut shutdown_rx: watch::Receiver<bool>,
    on_trigger: F,
) -> tokio::task::JoinHandle<()>
where
    F: FnOnce(SessionState) -> Fut + Send + 'static,
    Fut: Future<Output = ()> + Send + 'static,
{
    tokio::spawn(async move {
        loop {
            let (deadline, cancelled) = lease.snapshot();
            if cancelled {
                return;
            }
            if *shutdown_rx.borrow() {
                on_trigger(SessionState::Closed).await;
                return;
            }
            let now = Instant::now();
            if now >= deadline {
                on_trigger(SessionState::Expired).await;
                return;
            }
            tokio::select! {
                _ = tokio::time::sleep_until(deadline) => {
                    let (check_deadline, check_cancelled) = lease.snapshot();
                    if check_cancelled {
                        return;
                    }
                    if Instant::now() >= check_deadline {
                        on_trigger(SessionState::Expired).await;
                        return;
                    }
                }
                _ = lease.notify.notified() => {}
                changed = shutdown_rx.changed() => {
                    if changed.is_ok() && *shutdown_rx.borrow() {
                        on_trigger(SessionState::Closed).await;
                        return;
                    }
                }
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    #[tokio::test]
    async fn lease_expires_and_fires_watchdog() {
        let lease = SessionLease::new(Duration::from_millis(60));
        let (_tx, rx) = watch::channel(false);
        let fired = Arc::new(Mutex::new(None));
        let fired_clone = Arc::clone(&fired);
        let handle = spawn_watchdog(lease, rx, move |reason| async move {
            *fired_clone.lock().unwrap() = Some(reason);
        });
        handle.await.unwrap();
        assert_eq!(*fired.lock().unwrap(), Some(SessionState::Expired));
    }

    #[tokio::test]
    async fn renew_extends_lease_and_cancel_stops_watchdog() {
        let lease = SessionLease::new(Duration::from_millis(80));
        let (_tx, rx) = watch::channel(false);
        let fired = Arc::new(AtomicBool::new(false));
        let fired_clone = Arc::clone(&fired);
        let handle = spawn_watchdog(lease.clone(), rx, move |_| async move {
            fired_clone.store(true, Ordering::SeqCst);
        });
        tokio::time::sleep(Duration::from_millis(40)).await;
        lease.renew();
        tokio::time::sleep(Duration::from_millis(40)).await;
        assert!(!fired.load(Ordering::SeqCst));
        lease.cancel();
        handle.await.unwrap();
        assert!(!fired.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn shutdown_triggers_closed_cleanup() {
        let lease = SessionLease::new(Duration::from_secs(30));
        let (tx, rx) = watch::channel(false);
        let fired = Arc::new(Mutex::new(None));
        let fired_clone = Arc::clone(&fired);
        let handle = spawn_watchdog(lease, rx, move |reason| async move {
            *fired_clone.lock().unwrap() = Some(reason);
        });
        tx.send(true).unwrap();
        handle.await.unwrap();
        assert_eq!(*fired.lock().unwrap(), Some(SessionState::Closed));
    }
}
