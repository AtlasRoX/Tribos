//! Starts, watches and stops the Python backend (app/backend/desktop.py, which documents the line protocol).

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use tokio::sync::watch;

/// The backend announces its port before importing anything heavy, so a longer silence means it is broken.
const LISTEN_TIMEOUT: Duration = Duration::from_secs(30);
/// How long a stopping backend may finish its writes before the job object ends it.
const STOP_GRACE: Duration = Duration::from_secs(4);

/// Where the interpreter and the Tribos source are.
#[derive(Clone, Debug)]
pub struct Runtime {
    pub python: PathBuf,
    pub source: PathBuf,
}

impl Runtime {
    /// The installed layout (`runtime/` and `backend/` beside the app); a debug build uses the repository instead.
    pub fn locate(resources: &Path) -> Self {
        if cfg!(debug_assertions) {
            let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
            return Self { python: repo.join(".venv/Scripts/python.exe"), source: repo };
        }
        let resources = plain(resources);
        Self { python: resources.join("runtime").join("python.exe"), source: resources.join("backend") }
    }
}

/// `C:\dir` for `\\?\C:\dir`, the form Tauri gives. Python passes the prefix on to everything it starts and names its own
/// folders with it; the sandbox then took them for folders it must not read.
fn plain(path: &Path) -> PathBuf {
    match path.to_str().and_then(|p| p.strip_prefix(r"\\?\")) {
        Some(rest) if rest.as_bytes().get(1) == Some(&b':') => PathBuf::from(rest),
        _ => path.to_path_buf(),
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Endpoint {
    pub url: String,
    pub token: String,
}

#[derive(Clone, Debug)]
enum State {
    Starting,
    Listening(Endpoint),
    Failed(String),
}

#[derive(Deserialize)]
#[serde(tag = "event", rename_all = "lowercase")]
enum Event {
    Listening { port: u16 },
    Ready { ms: u64 },
    Error { detail: String },
}

struct Running {
    child: Child,
    stdin: Option<ChildStdin>,
    // Dropping the job kills whatever is left of the process tree.
    _job: job::Job,
}

pub struct Backend {
    runtime: Runtime,
    data_dir: PathBuf,
    state: watch::Sender<State>,
    running: Mutex<Option<Running>>,
    /// Counts the starts, so that the reader of an engine that was replaced no longer reports.
    run: AtomicU64,
}

impl Backend {
    pub fn new(runtime: Runtime, data_dir: PathBuf) -> Arc<Self> {
        Arc::new(Self { runtime, data_dir, state: watch::Sender::new(State::Starting), running: Mutex::new(None), run: AtomicU64::new(0) })
    }

    pub fn data_dir(&self) -> &Path {
        &self.data_dir
    }

    /// Starts the backend unless it runs already. `keys` are the saved API keys, by environment variable name.
    pub fn start(self: &Arc<Self>, keys: Map<String, Value>) {
        let mut running = self.running.lock().unwrap();
        if running.as_mut().is_some_and(|r| matches!(r.child.try_wait(), Ok(None))) {
            return;
        }
        let run = self.run.fetch_add(1, Ordering::SeqCst) + 1;
        self.state.send_replace(State::Starting);
        match self.spawn(keys, run) {
            Ok(r) => *running = Some(r),
            Err(e) => {
                self.state.send_replace(State::Failed(e));
            }
        }
    }

    fn spawn(self: &Arc<Self>, keys: Map<String, Value>, run: u64) -> Result<Running, String> {
        let token = new_token()?;
        std::fs::create_dir_all(self.data_dir.join("logs"))
            .map_err(|e| format!("Cannot create the data folder: {e}"))?;
        // The log of the run before is kept: after a crash the user starts the app again, and the reason would be gone.
        let log = self.data_dir.join("logs/backend-stderr.log");
        if std::fs::metadata(&log).is_ok_and(|m| m.len() > 0) {
            let _ = std::fs::rename(&log, self.data_dir.join("logs/backend-stderr.previous.log"));
        }
        let stderr = std::fs::File::create(&log).map_err(|e| format!("Cannot write to the data folder: {e}"))?;

        let mut command = Command::new(&self.runtime.python);
        command
            // -s, -P: packages come from the bundled runtime only, never from the user's own Python or the current folder.
            .args(["-s", "-P", "-X", "utf8", "-m", "app.backend.desktop"])
            .current_dir(&self.data_dir)
            .env_remove("PYTHONHOME")
            .env_remove("PYTHONSTARTUP")
            .env("PYTHONPATH", &self.runtime.source)
            .env("TRIBOS_DATA_DIR", &self.data_dir)
            .env("TRIBOS_CORS_ORIGINS", crate::PAGE_ORIGIN)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(stderr);
        if !cfg!(debug_assertions) {
            command.env("PYTHONDONTWRITEBYTECODE", "1"); // the build ships compiled bytecode
        }
        #[cfg(windows)]
        std::os::windows::process::CommandExt::creation_flags(&mut command, 0x0800_0000); // CREATE_NO_WINDOW

        let job = job::Job::new()?;
        let mut child = command.spawn().map_err(|e| format!("Cannot start {}: {e}", self.runtime.python.display()))?;
        // The backend blocks on its first input line, so it is inside the job before it can start anything itself.
        if let Err(e) = job.adopt(&child) {
            let _ = child.kill();
            return Err(e);
        }
        let mut stdin = child.stdin.take().expect("stdin is piped");
        writeln!(stdin, "{}", json!({ "token": token, "env": keys }))
            .map_err(|e| format!("The backend closed: {e}"))?;

        let stdout = child.stdout.take().expect("stdout is piped");
        let this = Arc::clone(self);
        std::thread::spawn(move || this.follow(BufReader::new(stdout), token, run));
        Ok(Running { child, stdin: Some(stdin), _job: job })
    }

    /// Reports a state of the given run, unless another one has started since.
    fn report(&self, run: u64, state: State) {
        self.state.send_if_modified(|now| {
            let current = self.run.load(Ordering::SeqCst) == run;
            if current {
                *now = state;
            }
            current
        });
    }

    /// Reads the backend's events until it exits.
    fn follow(&self, stdout: impl BufRead, token: String, run: u64) {
        let mut failure = None;
        for line in stdout.lines().map_while(Result::ok) {
            match serde_json::from_str::<Event>(&line) {
                Ok(Event::Listening { port }) => {
                    let url = format!("http://127.0.0.1:{port}");
                    self.report(run, State::Listening(Endpoint { url, token: token.clone() }));
                }
                Ok(Event::Ready { ms }) => eprintln!("backend ready in {ms} ms"),
                Ok(Event::Error { detail }) => failure = Some(detail),
                Err(_) => {}
            }
        }
        let reason = failure.unwrap_or_else(|| "The Tribos engine stopped.".into());
        self.report(run, State::Failed(reason));
    }

    /// Waits until the backend accepts connections, or says why it cannot.
    pub async fn endpoint(&self) -> Result<Endpoint, String> {
        let mut state = self.state.subscribe();
        let settled = tokio::time::timeout(LISTEN_TIMEOUT, state.wait_for(|s| !matches!(s, State::Starting))).await;
        match settled {
            Ok(Ok(s)) => match &*s {
                State::Listening(endpoint) => Ok(endpoint.clone()),
                State::Failed(reason) => Err(reason.clone()),
                State::Starting => unreachable!("wait_for excludes Starting"),
            },
            Ok(Err(_)) => Err("The Tribos engine is gone.".into()),
            Err(_) => Err("The Tribos engine did not start in time.".into()),
        }
    }

    /// Hands a changed key to the running backend (null removes it).
    pub fn send_key(&self, name: &str, value: Option<&str>) -> Result<(), String> {
        let mut running = self.running.lock().unwrap();
        let Some(stdin) = running.as_mut().and_then(|r| r.stdin.as_mut()) else { return Ok(()) };
        writeln!(stdin, "{}", json!({ "env": { name: value } }))
            .map_err(|e| format!("The engine did not take the key: {e}"))
    }

    /// Closing stdin asks the backend to finish; after the grace period the job object ends the whole tree.
    pub fn stop(&self) {
        let Some(mut running) = self.running.lock().unwrap().take() else { return };
        running.stdin.take();
        let deadline = Instant::now() + STOP_GRACE;
        while Instant::now() < deadline {
            if !matches!(running.child.try_wait(), Ok(None)) {
                break;
            }
            std::thread::sleep(Duration::from_millis(25));
        }
    }
}

fn new_token() -> Result<String, String> {
    let mut bytes = [0u8; 32];
    getrandom::fill(&mut bytes).map_err(|e| format!("No secure random numbers: {e}"))?;
    Ok(bytes.iter().map(|b| format!("{b:02x}")).collect())
}

/// A Windows Job Object that kills its processes when the last handle closes, which the kernel also does if the
/// shell crashes or is ended from Task Manager. Solver and sandbox processes therefore never outlive the app.
#[cfg(windows)]
mod job {
    use std::os::windows::io::AsRawHandle;
    use std::process::Child;

    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation, SetInformationJobObject,
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };

    pub struct Job(HANDLE);

    // A job handle is a kernel object reference that any thread may use.
    unsafe impl Send for Job {}

    impl Job {
        pub fn new() -> Result<Self, String> {
            unsafe {
                let handle = CreateJobObjectW(std::ptr::null(), std::ptr::null());
                if handle.is_null() {
                    return Err(last_error("create the process group"));
                }
                let job = Self(handle);
                let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
                info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
                let size = std::mem::size_of_val(&info) as u32;
                let info = std::ptr::from_ref(&info).cast();
                if SetInformationJobObject(handle, JobObjectExtendedLimitInformation, info, size) == 0 {
                    return Err(last_error("configure the process group"));
                }
                Ok(job)
            }
        }

        pub fn adopt(&self, child: &Child) -> Result<(), String> {
            match unsafe { AssignProcessToJobObject(self.0, child.as_raw_handle() as HANDLE) } {
                0 => Err(last_error("add the engine to the process group")),
                _ => Ok(()),
            }
        }
    }

    impl Drop for Job {
        fn drop(&mut self) {
            unsafe { CloseHandle(self.0) };
        }
    }

    fn last_error(what: &str) -> String {
        format!("Cannot {what}: {}", std::io::Error::last_os_error())
    }
}

/// Other systems: closing stdin already stops the backend.
#[cfg(not(windows))]
mod job {
    pub struct Job;

    impl Job {
        pub fn new() -> Result<Self, String> {
            Ok(Self)
        }

        pub fn adopt(&self, _child: &std::process::Child) -> Result<(), String> {
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_engine_is_started_by_its_plain_path() {
        assert_eq!(plain(Path::new(r"\\?\A:\TribosApp")), Path::new(r"A:\TribosApp"));
        assert_eq!(plain(Path::new(r"C:\Tribos")), Path::new(r"C:\Tribos"));
        // A network share has no drive letter: its long form is another path, so it stays as it is.
        assert_eq!(plain(Path::new(r"\\?\UNC\server\share")), Path::new(r"\\?\UNC\server\share"));
    }

    #[test]
    fn tokens_are_long_and_unique() {
        let (a, b) = (new_token().unwrap(), new_token().unwrap());
        assert_eq!(a.len(), 64);
        assert_ne!(a, b);
    }

    #[test]
    fn follow_reports_the_port_then_the_failure() {
        let backend = Backend::new(Runtime { python: "x".into(), source: "x".into() }, "x".into());
        let mut seen = backend.state.subscribe();
        backend.follow("noise\n{\"event\":\"listening\",\"port\":5123}\n".as_bytes(), "t".into(), 0);
        // The stream ended, so the last state is the failure; the endpoint was published before it.
        assert!(matches!(&*seen.borrow_and_update(), State::Failed(r) if r == "The Tribos engine stopped."));
        backend.follow("{\"event\":\"error\",\"detail\":\"no module\"}\n".as_bytes(), "t".into(), 0);
        assert!(matches!(&*seen.borrow_and_update(), State::Failed(r) if r == "no module"));
    }

    #[test]
    fn an_engine_that_was_replaced_no_longer_reports() {
        let backend = Backend::new(Runtime { python: "x".into(), source: "x".into() }, "x".into());
        backend.run.store(2, Ordering::SeqCst);
        backend.follow("{\"event\":\"error\",\"detail\":\"no module\"}\n".as_bytes(), "t".into(), 1);
        assert!(matches!(&*backend.state.borrow(), State::Starting));
    }

    #[cfg(windows)]
    #[test]
    fn dropping_the_job_kills_the_child() {
        let mut child = Command::new("ping").args(["-n", "30", "127.0.0.1"]).stdout(Stdio::null()).spawn().unwrap();
        let job = job::Job::new().unwrap();
        job.adopt(&child).unwrap();
        assert!(matches!(child.try_wait(), Ok(None)));
        drop(job);
        let deadline = Instant::now() + Duration::from_secs(5);
        while matches!(child.try_wait(), Ok(None)) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(matches!(child.try_wait(), Ok(Some(_))));
    }
}
