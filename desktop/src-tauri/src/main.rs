//! The Tribos window. The page is bundled in this executable, so it shows at once; the Python engine starts beside
//! it and the page connects as soon as the engine listens.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod backend;
mod closing;
mod downloads;
mod keys;

use std::sync::Arc;
use std::time::Instant;

use backend::{Backend, Endpoint, Runtime};
use closing::Closing;
use downloads::Downloads;
use tauri::webview::NewWindowResponse;
use tauri::{AppHandle, Manager, RunEvent, State, Url, WebviewUrl, WebviewWindowBuilder, WindowEvent};
use tauri_plugin_opener::OpenerExt;
use tauri_plugin_window_state::StateFlags;

/// The bundled page's origin on Windows. It is the same on every launch, so the browser storage that holds the
/// conversation history persists; the engine's port changes each time.
pub const PAGE_ORIGIN: &str = "http://tauri.localhost";

type Engine = Arc<Backend>;

#[tauri::command]
async fn backend_info(engine: State<'_, Engine>) -> Result<Endpoint, String> {
    engine.endpoint().await
}

#[tauri::command(async)]
fn restart_backend(engine: State<'_, Engine>) {
    engine.stop();
    engine.start(keys::all(engine.data_dir()));
}

#[tauri::command(async)]
fn list_keys() -> Vec<keys::KeyInfo> {
    keys::list()
}

#[tauri::command(async)]
fn set_key(name: String, value: String, engine: State<'_, Engine>) -> Result<(), String> {
    let value = value.trim();
    keys::save(&name, value)?;
    engine.send_key(&name, (!value.is_empty()).then_some(value))
}

#[tauri::command(async)]
fn open_data_folder(app: AppHandle, engine: State<'_, Engine>) -> Result<(), String> {
    app.opener().open_path(engine.data_dir().to_string_lossy(), None::<&str>).map_err(|e| e.to_string())
}

#[tauri::command(async)]
fn show_download(id: usize, app: AppHandle, downloads: State<'_, Downloads>) -> Result<(), String> {
    let path = downloads.path(id).ok_or("This file was not downloaded by Tribos")?;
    app.opener().reveal_item_in_dir(path).map_err(|e| e.to_string())
}

#[tauri::command]
fn set_answering(answering: bool, closing: State<'_, Closing>) {
    closing.set_answering(answering);
}

fn is_page(url: &Url) -> bool {
    url.origin().ascii_serialization() == PAGE_ORIGIN
}

/// Web links open in the user's browser. Other schemes (file:, custom protocols) are dropped: answers contain links
/// from the web, and none of them may start a program.
fn open_in_browser(app: &AppHandle, url: &Url) {
    if matches!(url.scheme(), "http" | "https" | "mailto") {
        let _ = app.opener().open_url(url.as_str(), None::<&str>);
    }
}

fn main() {
    tauri::Builder::default()
        // Must be first: a second launch only brings the first window to the front.
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
            if let Some(window) = app.get_webview_window("main") {
                let _ = window.unminimize();
                let _ = window.show();
                let _ = window.set_focus();
            }
        }))
        // Not the visibility: closing hides the window first, and a remembered "hidden" would never show it again.
        // Nor the title bar: a version that had one would bring it back.
        .plugin(
            tauri_plugin_window_state::Builder::default()
                .with_state_flags(StateFlags::all() - StateFlags::VISIBLE - StateFlags::DECORATIONS)
                .build(),
        )
        .plugin(tauri_plugin_opener::init())
        .manage(Downloads::default())
        .manage(Closing::default())
        .invoke_handler(tauri::generate_handler![
            backend_info,
            restart_backend,
            list_keys,
            set_key,
            open_data_folder,
            show_download,
            set_answering
        ])
        .setup(|app| {
            // Not %LOCALAPPDATA%\Tribos: that is where the per-user installer puts the program.
            let data_dir = app.path().app_local_data_dir()?.join("data");
            let engine = Backend::new(Runtime::locate(&app.path().resource_dir()?), data_dir);
            app.manage(Arc::clone(&engine));
            // Off the main thread, so the window does not wait for the process to be created.
            std::thread::spawn(move || engine.start(keys::all(engine.data_dir())));

            let (links, popups) = (app.handle().clone(), app.handle().clone());
            WebviewWindowBuilder::new(app, "main", WebviewUrl::default())
                .title("Tribos")
                .inner_size(1360.0, 860.0)
                .min_inner_size(720.0, 520.0)
                .disable_drag_drop_handler() // the page takes dropped files itself; Tauri's handler would swallow them
                .decorations(false) // the page draws the window buttons (web/src/components/WindowControls.tsx)
                .background_color(tauri::window::Color(5, 6, 15, 255)) // the dark theme's page colour: no white flash
                .on_navigation(move |url| {
                    let inside = is_page(url) || matches!(url.scheme(), "blob" | "about");
                    if !inside {
                        open_in_browser(&links, url);
                    }
                    inside
                })
                .on_download(downloads::on_download)
                .on_new_window(move |url, _features| {
                    if url.scheme() == "blob" {
                        return NewWindowResponse::Allow; // a preview of a file the answer produced
                    }
                    open_in_browser(&popups, &url);
                    NewWindowResponse::Deny
                })
                .build()?;
            Ok(())
        })
        .on_window_event(|window, event| {
            let WindowEvent::CloseRequested { api, .. } = event else { return };
            if window.label() != "main" {
                return;
            }
            // Alt+F4 and the taskbar close the window without the page: it asks first while an answer is written.
            if window.state::<Closing>().must_ask(Instant::now()) {
                api.prevent_close();
                if let Some(page) = window.app_handle().get_webview_window("main") {
                    let _ = page.unminimize();
                    let _ = page.set_focus();
                    let _ = page.eval("window.dispatchEvent(new Event('tribos-close-asked'))");
                }
                return;
            }
            // Vanish at once; the engine then finishes its writes unseen.
            let _ = window.hide();
        })
        .build(tauri::generate_context!())
        .expect("the Tribos window could not be created")
        .run(|app, event| {
            if let RunEvent::Exit = event {
                app.state::<Engine>().stop();
            }
        });
}
