"use client";

import { useCallback, useEffect, useState } from "react";
import {
  listDesktopKeys,
  openDesktopDataFolder,
  restartDesktopBackend,
  setDesktopKey,
  type DesktopKey,
} from "@/lib/desktop";
import { SettingRow } from "@/components/settings/SettingsDialog";
import settings from "@/components/settings/Settings.module.css";
import { errorMessage } from "@/services/apiClient";
import styles from "./DesktopSettings.module.css";

/** Runs one action at a time and keeps what went wrong. */
function useAction() {
  const [busy, setBusy] = useState<string | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const run = useCallback(async (what: string, action: () => Promise<void>) => {
    setBusy(what);
    setProblem(null);
    try {
      await action();
    } catch (err) {
      setProblem(errorMessage(err, "The action failed"));
    } finally {
      setBusy(null);
    }
  }, []);
  return { busy, problem, setProblem, run };
}

/** Windows app: the keys of the search and data services (the AI providers have their own section). */
export function DesktopKeys({ onKeysChanged }: {
  /** A key changed: the page re-reads what is available. */
  onKeysChanged: () => void;
}) {
  const [keys, setKeys] = useState<DesktopKey[]>([]);
  const [drafts, setDrafts] = useState<Record<string, string>>({});
  const { busy, problem, setProblem, run } = useAction();

  useEffect(() => {
    let live = true;
    listDesktopKeys()
      .then((list) => live && setKeys(list))
      .catch((err) => live && setProblem(errorMessage(err, "The saved keys could not be read")));
    return () => {
      live = false;
    };
  }, [setProblem]);

  const save = (name: string, value: string) =>
    run(name, async () => {
      await setDesktopKey(name, value);
      setDrafts((d) => ({ ...d, [name]: "" }));
      setKeys(await listDesktopKeys());
      onKeysChanged();
    });

  return (
    <section aria-labelledby="desktop-keys-title">
      <h4 id="desktop-keys-title" className={settings.group}>Search and data services</h4>
      <p className={settings.note}>Optional. Their keys are kept the same way.</p>
      <ul className={styles.list}>
        {keys.map((k) => {
          const draft = drafts[k.name] ?? "";
          return (
            <li key={k.name}>
              <form
                className={styles.row}
                onSubmit={(e) => {
                  e.preventDefault();
                  if (draft.trim()) void save(k.name, draft.trim());
                }}
              >
                <label htmlFor={`desktop-key-${k.name}`} className={styles.label}>
                  {k.label}
                  <span className={styles.purpose}>{k.purpose}</span>
                </label>
                <input
                  id={`desktop-key-${k.name}`}
                  className="field"
                  type="password"
                  autoComplete="off"
                  spellCheck={false}
                  placeholder={k.saved ? "Saved. Type to replace" : "Not set"}
                  value={draft}
                  onChange={(e) => setDrafts((d) => ({ ...d, [k.name]: e.target.value }))}
                />
                {k.saved && !draft.trim() ? (
                  <button
                    type="button"
                    className="btn"
                    disabled={busy !== null}
                    onClick={() => void save(k.name, "")}
                    aria-label={`Remove the ${k.label} key`}
                  >
                    Remove
                  </button>
                ) : (
                  <button
                    type="submit"
                    className="btn"
                    disabled={busy !== null || !draft.trim()}
                    aria-label={`Save the ${k.label} key`}
                  >
                    Save
                  </button>
                )}
              </form>
            </li>
          );
        })}
      </ul>
      {problem && <div className="settings-field-error" role="alert">{problem}</div>}
    </section>
  );
}

/** Windows app: where the work is kept, and restarting the engine. */
export function DesktopEngine({ onRestarted }: {
  /** The engine was restarted: its address and token are new. */
  onRestarted: () => Promise<void>;
}) {
  const { busy, problem, run } = useAction();
  return (
    <>
      <SettingRow label="Your files" hint="Research, uploads and logs are kept on this PC.">
        {({ id }) => (
          <button id={id} type="button" className="btn" onClick={() => void run("folder", openDesktopDataFolder)}>Open folder</button>
        )}
      </SettingRow>
      <SettingRow label="Engine" hint="Restart it if answers stop arriving. A running answer is lost; saved chats are not.">
        {({ id }) => (
          <button
            id={id}
            type="button"
            className="btn"
            disabled={busy !== null}
            onClick={() => void run("restart", async () => {
              await restartDesktopBackend();
              await onRestarted();
            })}
          >
            {busy === "restart" ? "Restarting…" : "Restart engine"}
          </button>
        )}
      </SettingRow>
      {problem && <div className="settings-field-error" role="alert">{problem}</div>}
    </>
  );
}
