//! Downloads of the page. The window has no browser toolbar that would show them, so the page is told how each one
//! ended (web/src/lib/saveFile.ts), and it can ask to show a file in its folder.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use tauri::webview::DownloadEvent;
use tauri::{Manager, Url, Webview};

/// The files downloaded since the start. The page names one by its place in this list and never by a path: it can
/// show only what it downloaded.
#[derive(Default)]
pub struct Downloads(Mutex<Vec<(Url, PathBuf)>>);

impl Downloads {
    pub fn path(&self, id: usize) -> Option<PathBuf> {
        self.0.lock().unwrap().get(id).map(|(_, path)| path.clone())
    }

    fn started(&self, url: Url, path: PathBuf) {
        self.0.lock().unwrap().push((url, path));
    }

    /// The newest download from `url`, with the path it was really saved to.
    fn finished(&self, url: &Url, saved: Option<PathBuf>) -> Option<(usize, PathBuf)> {
        let mut files = self.0.lock().unwrap();
        let id = files.iter().rposition(|(from, _)| from == url)?;
        if let Some(path) = saved {
            files[id].1 = path;
        }
        Some((id, files[id].1.clone()))
    }
}

fn report(id: usize, path: &Path, success: bool) -> serde_json::Value {
    let text = |part: Option<&std::ffi::OsStr>| part.map(|p| p.to_string_lossy().into_owned()).unwrap_or_default();
    serde_json::json!({
        "id": id,
        "name": text(path.file_name()),
        "folder": text(path.parent().and_then(Path::file_name)),
        "success": success,
    })
}

pub fn on_download(webview: Webview, event: DownloadEvent<'_>) -> bool {
    let downloads = webview.state::<Downloads>();
    match event {
        DownloadEvent::Requested { url, destination } => downloads.started(url, destination.clone()),
        DownloadEvent::Finished { url, path, success } => {
            if let Some((id, path)) = downloads.finished(&url, path) {
                let detail = report(id, &path, success);
                let _ = webview
                    .eval(format!("window.dispatchEvent(new CustomEvent('tribos-download', {{ detail: {detail} }}))"));
            }
        }
        _ => {}
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_page_learns_the_name_and_folder_of_the_saved_file() {
        let downloads = Downloads::default();
        let url = Url::parse("blob:http://tauri.localhost/1").unwrap();
        downloads.started(url.clone(), PathBuf::from(r"C:\Users\a\Downloads\report.pdf"));
        let saved = PathBuf::from(r"C:\Users\a\Downloads\report (1).pdf");
        let (id, path) = downloads.finished(&url, Some(saved.clone())).unwrap();
        assert_eq!(downloads.path(id), Some(saved));
        let told = report(id, &path, true);
        assert_eq!(
            told,
            serde_json::json!({ "id": 0, "name": "report (1).pdf", "folder": "Downloads", "success": true })
        );
    }

    #[test]
    fn only_a_downloaded_file_can_be_shown() {
        let downloads = Downloads::default();
        assert_eq!(downloads.path(0), None);
        assert_eq!(downloads.finished(&Url::parse("blob:http://tauri.localhost/2").unwrap(), None), None);
    }
}
