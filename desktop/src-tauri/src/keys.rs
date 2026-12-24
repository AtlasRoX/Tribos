//! API keys in the Windows Credential Manager, encrypted by Windows for the signed-in user.

use std::path::Path;

use keyring::{Entry, Error};
use serde::Serialize;
use serde_json::{Map, Value};

const SERVICE: &str = "Tribos";

/// The keys of the built-in AI providers (tribos/utils/llm/providers.py), by environment variable name.
const MODEL_KEYS: &[&str] = &[
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "META_API_KEY",
    "XAI_API_KEY",
    "DEEPSEEK_API_KEY",
    "MISTRAL_API_KEY",
    "OPENROUTER_API_KEY",
    "GROQ_API_KEY",
    "TOGETHER_API_KEY",
    "NVIDIA_API_KEY",
];

/// The key of an AI provider the user added is named by this prefix and the provider's id in capitals.
const ADDED_PREFIX: &str = "TRIBOS_PROVIDER_KEY_";

/// The other keys the settings page offers: environment variable name, label, what it is for.
const KEYS: &[(&str, &str, &str)] = &[
    ("TAVILY_API_KEY", "Tavily", "Full web search; the free plan is enough"),
    ("TRIBOS_S2_API_KEY", "Semantic Scholar", "Higher literature search limits"),
    ("TRIBOS_MP_API_KEY", "Materials Project", "Crystal and electronic material data"),
];

#[derive(Serialize)]
pub struct KeyInfo {
    name: &'static str,
    label: &'static str,
    purpose: &'static str,
    saved: bool,
}

fn is_added(name: &str) -> bool {
    name.strip_prefix(ADDED_PREFIX).is_some_and(|id| {
        (2..=31).contains(&id.len())
            && id.starts_with(|c: char| c.is_ascii_uppercase())
            && id.bytes().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
    })
}

fn known(name: &str) -> Result<(), String> {
    if MODEL_KEYS.contains(&name) || KEYS.iter().any(|k| k.0 == name) || is_added(name) {
        return Ok(());
    }
    Err("Unknown key name.".into())
}

/// The key names of the providers the user added. The engine keeps those providers in the data folder.
fn added(data_dir: &Path) -> Vec<String> {
    let stored = std::fs::read(data_dir.join("providers.json")).ok();
    let stored: Value = stored.and_then(|s| serde_json::from_slice(&s).ok()).unwrap_or_default();
    let custom = stored["custom"].as_array().cloned().unwrap_or_default();
    let ids = custom.iter().filter_map(|p| p["id"].as_str());
    ids.map(|id| format!("{ADDED_PREFIX}{}", id.to_uppercase().replace('-', "_"))).filter(|n| is_added(n)).collect()
}

fn read(name: &str) -> Option<String> {
    Entry::new(SERVICE, name).ok()?.get_password().ok()
}

/// Which of the other keys are saved (the engine reports the AI providers). The values themselves never go back to the page.
pub fn list() -> Vec<KeyInfo> {
    KEYS.iter().map(|&(name, label, purpose)| KeyInfo { name, label, purpose, saved: read(name).is_some() }).collect()
}

/// Every saved key, for the backend.
pub fn all(data_dir: &Path) -> Map<String, Value> {
    let fixed = MODEL_KEYS.iter().copied().chain(KEYS.iter().map(|k| k.0)).map(String::from);
    fixed.chain(added(data_dir)).filter_map(|name| read(&name).map(|key| (name, Value::String(key)))).collect()
}

/// Saves a key; an empty value deletes it. Only names this app manages are accepted.
pub fn save(name: &str, value: &str) -> Result<(), String> {
    known(name)?;
    let entry = Entry::new(SERVICE, name).map_err(|e| e.to_string())?;
    let result = if value.is_empty() { entry.delete_credential() } else { entry.set_password(value) };
    match result {
        Ok(()) | Err(Error::NoEntry) => Ok(()),
        Err(e) => Err(format!("Windows could not store the key: {e}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_listed_names_are_accepted() {
        assert!(known("OPENAI_API_KEY").is_ok());
        assert!(save("TRIBOS_API_TOKENS", "x").is_err());
        assert!(save("PATH", "x").is_err());
        assert!(known("ANTHROPIC_API_KEY").is_ok());
        assert!(known("TRIBOS_PROVIDER_KEY_MY_LAB").is_ok());
        for bad in
            ["TRIBOS_PROVIDER_KEY_", "TRIBOS_PROVIDER_KEY_x", "TRIBOS_PROVIDER_KEY_A=B", "TRIBOS_PROVIDER_KEY_1A"]
        {
            assert!(known(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn added_providers_are_read_from_the_data_folder() {
        let dir = std::env::temp_dir().join(format!("tribos-keys-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert!(added(&dir).is_empty());
        std::fs::write(dir.join("providers.json"), r#"{"custom": [{"id": "my-lab"}, {"id": "a=b"}, 7]}"#).unwrap();
        assert_eq!(added(&dir), ["TRIBOS_PROVIDER_KEY_MY_LAB"]);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
