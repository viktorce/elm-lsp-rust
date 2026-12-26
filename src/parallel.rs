//! Work that is the same for many items, spread over a few threads.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// The threads that `in_parallel` starts at most. Parsing a file takes
/// little time, and each thread holds what it builds until it is taken in.
const MAX_THREADS: usize = 8;

/// The stack of each thread. Syntax trees are walked by recursion, which
/// the main thread's 8 MiB hold to about 15,000 levels of nesting.
const STACK_SIZE: usize = 64 * 1024 * 1024;

/// `f` of each item, in the order of the items. The items are shared out
/// over a few threads, and worked out on the calling thread where there is
/// one item, one core, or the system starts no thread.
///
/// A thread takes a few items at a time, so one that is slow or has the
/// longest files holds up no other. Each starts the next one while items are
/// left, so there is none to wait for that the system gives a core only after
/// the work is done, which it does on a busy machine.
pub fn in_parallel<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let threads = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(MAX_THREADS)
        .min(items.len());
    if threads <= 1 {
        return items.iter().map(f).collect();
    }
    let work = Work {
        items,
        f,
        at_a_time: (items.len() / (threads * 8)).max(1),
        next: AtomicUsize::new(0),
        done: Mutex::new(Vec::with_capacity(items.len())),
    };
    std::thread::scope(|scope| {
        if !work.start(scope, threads) {
            work.run();
        }
    });
    let mut done = work.done.into_inner().unwrap_or_else(|e| e.into_inner());
    done.sort_unstable_by_key(|(first, _)| *first);
    done.into_iter().flat_map(|(_, results)| results).collect()
}

struct Work<'i, T, R, F> {
    items: &'i [T],
    f: F,
    at_a_time: usize,
    /// The first item that no thread has taken
    next: AtomicUsize,
    /// What the threads worked out, each part with the place of its first item
    done: Mutex<Vec<(usize, Vec<R>)>>,
}

impl<T: Sync, R: Send, F: Fn(&T) -> R + Sync> Work<'_, T, R, F> {
    /// Start a thread that works on the items, after it has started the next
    /// of `threads` where items are left. `false` where the system starts none.
    fn start<'scope>(
        &'scope self,
        scope: &'scope std::thread::Scope<'scope, '_>,
        threads: usize,
    ) -> bool {
        std::thread::Builder::new()
            .stack_size(STACK_SIZE)
            .spawn_scoped(scope, move || {
                let taken = self.take();
                if threads > 1 && self.next.load(Ordering::Relaxed) < self.items.len() {
                    self.start(scope, threads - 1);
                }
                self.work_on(taken);
                self.run();
            })
            .is_ok()
    }

    /// The place of the next items that no thread has taken
    fn take(&self) -> usize {
        self.next.fetch_add(self.at_a_time, Ordering::Relaxed)
    }

    fn work_on(&self, first: usize) {
        let Some(items) = self.items.get(first..) else {
            return;
        };
        let results = items.iter().take(self.at_a_time).map(&self.f).collect();
        let mut done = self.done.lock().unwrap_or_else(|e| e.into_inner());
        done.push((first, results));
    }

    /// Work on items until all are taken
    fn run(&self) {
        while self.next.load(Ordering::Relaxed) < self.items.len() {
            self.work_on(self.take());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_results_keep_the_order_of_the_items() {
        assert!(in_parallel(&Vec::<usize>::new(), |n| *n).is_empty());
        assert_eq!(in_parallel(&[7], |n| n + 1), vec![8]);
        let items: Vec<usize> = (0..1000).collect();
        assert_eq!(
            in_parallel(&items, |n| n * 2),
            (0..1000).map(|n| n * 2).collect::<Vec<_>>()
        );
    }

    #[test]
    fn slow_items_keep_their_places() {
        let items: Vec<u64> = (0..200).collect();
        let results = in_parallel(&items, |n| {
            if n % 37 == 0 {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            n + 1
        });
        assert_eq!(results, (1..=200).collect::<Vec<u64>>());
    }

    #[test]
    fn a_panic_of_one_item_reaches_the_caller() {
        let items: Vec<usize> = (0..100).collect();
        let outcome = std::panic::catch_unwind(|| {
            in_parallel(&items, |n| {
                assert_ne!(*n, 57, "item 57");
                *n
            })
        });
        assert!(outcome.is_err());
    }

    #[test]
    fn a_worker_holds_deep_recursion() {
        fn depth(n: usize) -> usize {
            let frame = [n; 32];
            if n == 0 {
                frame[1]
            } else {
                depth(n - 1) + frame[2] - frame[3] + 1
            }
        }
        // Far more than the default stack of a spawned thread holds
        let items = vec![50_000; 4];
        assert_eq!(in_parallel(&items, |n| depth(*n)), vec![50_000; 4]);
    }
}
