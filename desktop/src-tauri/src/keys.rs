//! API keys in the Windows Credential Manager, encrypted by Windows for the signed-in user.

use keyring::{Entry, Error};
use serde::Serialize;
use serde_json::{Map, Value};

const SERVICE: &str = "Tribos";

/// The keys the settings page offers: environment variable name, label, what it is for.
const KEYS: &[(&str, &str, &str)] = &[
    ("META_API_KEY", "Meta", "The default model, Muse Spark"),
    ("OPENAI_API_KEY", "OpenAI", "OpenAI models"),
    ("NVIDIA_API_KEY", "NVIDIA NIM", "NVIDIA-hosted models"),
    ("TAVILY_API_KEY", "Tavily", "Web search"),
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

fn known(name: &str) -> Result<&'static str, String> {
    KEYS.iter().map(|k| k.0).find(|k| *k == name).ok_or_else(|| "Unknown key name.".into())
}

fn read(name: &str) -> Option<String> {
    Entry::new(SERVICE, name).ok()?.get_password().ok()
}

/// Which keys are saved. The values themselves never go back to the page.
pub fn list() -> Vec<KeyInfo> {
    KEYS.iter().map(|&(name, label, purpose)| KeyInfo { name, label, purpose, saved: read(name).is_some() }).collect()
}

/// Every saved key, for the backend.
pub fn all() -> Map<String, Value> {
    KEYS.iter().filter_map(|k| Some((k.0.to_string(), Value::String(read(k.0)?)))).collect()
}

/// Saves a key; an empty value deletes it. Returns the name when it is one this app manages.
pub fn save(name: &str, value: &str) -> Result<&'static str, String> {
    let name = known(name)?;
    let entry = Entry::new(SERVICE, name).map_err(|e| e.to_string())?;
    let result = if value.is_empty() { entry.delete_credential() } else { entry.set_password(value) };
    match result {
        Ok(()) | Err(Error::NoEntry) => Ok(name),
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
    }
}
