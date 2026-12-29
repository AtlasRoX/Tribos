fn main() {
    // Listing the commands makes each one a permission: the page can call only what capabilities/main.json grants.
    tauri_build::try_build(tauri_build::Attributes::new().app_manifest(tauri_build::AppManifest::new().commands(&[
        "backend_info",
        "restart_backend",
        "list_keys",
        "set_key",
        "open_data_folder",
        "show_download",
        "set_answering",
    ])))
    .expect("tauri build script failed");
}
