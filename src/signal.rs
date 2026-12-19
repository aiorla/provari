//! Graceful interrupt handling (`SIGINT`/`SIGTERM` on Unix, console control
//! events on Windows) for checkpointed `provari prove` searches.
//!
//! Installing a [`Guard`] intercepts the first interrupt to set a shared
//! `AtomicBool` so df-pn unwinds cleanly and saves a checkpoint, then restores
//! the default handler so a second interrupt terminates immediately.

use std::sync::atomic::AtomicBool;

static INTERRUPTED: AtomicBool = AtomicBool::new(false);

/// Active interrupt handler registration. Restores the previous OS handlers
/// when the last live guard is dropped.
pub struct Guard {
    _private: (),
}

impl Guard {
    /// Returns the shared stop flag wired into `Dfpn::set_stop`.
    pub fn flag(&self) -> &'static AtomicBool {
        &INTERRUPTED
    }
}

#[cfg(unix)]
mod imp {
    use std::ffi::c_int;
    use std::sync::Mutex;
    use std::sync::atomic::Ordering;

    use super::{Guard, INTERRUPTED};

    const SIGINT: c_int = 2;
    const SIGTERM: c_int = 15;
    const SIG_DFL: usize = 0;
    const SIG_IGN: usize = 1;
    const SIG_ERR: usize = usize::MAX;

    unsafe extern "C" {
        fn signal(sig: c_int, handler: usize) -> usize;
    }

    extern "C" fn handle(sig: c_int) {
        INTERRUPTED.store(true, Ordering::Relaxed);
        // Restore default handler so a second Ctrl+C / SIGTERM exits at once.
        // SAFETY: `signal` is async-signal-safe and `SIG_DFL` is valid.
        unsafe {
            signal(sig, SIG_DFL);
        }
    }

    struct State {
        active: usize,
        prev_int: Option<usize>,
        prev_term: Option<usize>,
    }

    static STATE: Mutex<State> = Mutex::new(State {
        active: 0,
        prev_int: None,
        prev_term: None,
    });

    fn install_one(sig: c_int) -> Option<usize> {
        let handler = handle as *const () as usize;
        // SAFETY: `handle` is an `extern "C"` function that only performs an
        // atomic store and resets the disposition with `signal(sig, SIG_DFL)`.
        let prev = unsafe { signal(sig, handler) };
        if prev == SIG_IGN {
            // Preserve ignored signals (e.g. backgrounded jobs).
            unsafe {
                signal(sig, SIG_IGN);
            }
            None
        } else if prev == SIG_ERR {
            None
        } else {
            Some(prev)
        }
    }

    impl Guard {
        pub fn install() -> Guard {
            let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
            if state.active == 0 {
                INTERRUPTED.store(false, Ordering::SeqCst);
                state.prev_int = install_one(SIGINT);
                state.prev_term = install_one(SIGTERM);
            }
            state.active += 1;
            Guard { _private: () }
        }
    }

    impl Drop for Guard {
        fn drop(&mut self) {
            let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
            state.active = state.active.saturating_sub(1);
            if state.active == 0 {
                if let Some(prev) = state.prev_int.take() {
                    // SAFETY: `prev` was returned by `signal(SIGINT, ...)`.
                    unsafe {
                        signal(SIGINT, prev);
                    }
                }
                if let Some(prev) = state.prev_term.take() {
                    // SAFETY: `prev` was returned by `signal(SIGTERM, ...)`.
                    unsafe {
                        signal(SIGTERM, prev);
                    }
                }
                INTERRUPTED.store(false, Ordering::SeqCst);
            }
        }
    }
}

#[cfg(windows)]
mod imp {
    use std::sync::Mutex;
    use std::sync::atomic::Ordering;

    use super::{Guard, INTERRUPTED};

    const CTRL_C_EVENT: u32 = 0;
    const CTRL_BREAK_EVENT: u32 = 1;
    const CTRL_CLOSE_EVENT: u32 = 2;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn SetConsoleCtrlHandler(
            handler: Option<unsafe extern "system" fn(u32) -> i32>,
            add: i32,
        ) -> i32;
    }

    unsafe extern "system" fn handle(ctrl_type: u32) -> i32 {
        match ctrl_type {
            CTRL_C_EVENT | CTRL_BREAK_EVENT | CTRL_CLOSE_EVENT => {
                i32::from(!INTERRUPTED.swap(true, Ordering::Relaxed))
            }
            _ => 0,
        }
    }

    static ACTIVE: Mutex<usize> = Mutex::new(0);

    impl Guard {
        pub fn install() -> Guard {
            let mut active = ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
            if *active == 0 {
                INTERRUPTED.store(false, Ordering::SeqCst);
                // SAFETY: `handle` matches `PHANDLER_ROUTINE` and only flips an atomic.
                unsafe {
                    SetConsoleCtrlHandler(Some(handle), 1);
                }
            }
            *active += 1;
            Guard { _private: () }
        }
    }

    impl Drop for Guard {
        fn drop(&mut self) {
            let mut active = ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
            *active = active.saturating_sub(1);
            if *active == 0 {
                // SAFETY: removes the handler installed in `install`.
                unsafe {
                    SetConsoleCtrlHandler(Some(handle), 0);
                }
                INTERRUPTED.store(false, Ordering::SeqCst);
            }
        }
    }
}

#[cfg(not(any(unix, windows)))]
mod imp {
    use std::sync::atomic::Ordering;

    use super::{Guard, INTERRUPTED};

    impl Guard {
        pub fn install() -> Guard {
            INTERRUPTED.store(false, Ordering::SeqCst);
            Guard { _private: () }
        }
    }
}
