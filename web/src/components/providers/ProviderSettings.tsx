"use client";

// Settings, "AI providers": every provider Tribos can use, its key and its models, and a form for any other one.

import React, { useId, useState } from "react";
import { ChevronDown } from "lucide-react";
import { askConfirm } from "@/lib/confirm";
import type { SessionKeys } from "@/lib/models";
import { ApiError, errorMessage, type AuthHeaders } from "@/services/apiClient";
import {
  addProvider, chooseModels, loadModels, removeProvider, type AiProvider, type ProviderList, type ProviderModel,
} from "@/services/providerService";
import settings from "@/components/settings/Settings.module.css";
import styles from "./Providers.module.css";

const reason = (err: unknown, fallback: string) =>
  err instanceof ApiError && err.detail ? err.detail : errorMessage(err, fallback);

export interface ProviderActions {
  backendUrl: string;
  authHeaders: AuthHeaders;
  desktop: boolean;
  sessionKeys: SessionKeys;
  /** Keeps a key: in the Windows Credential Manager, or on this page. "" removes it. */
  onKey: (provider: AiProvider, key: string) => Promise<void>;
  /** The provider's models changed, or it was added or removed. */
  onChanged: (providerId: string) => Promise<unknown>;
}

/** Runs one action at a time and keeps what went wrong. */
function useAction(first = "") {
  const [busy, setBusy] = useState("");
  const [problem, setProblem] = useState(first);
  const run = async (what: string, fallback: string, action: () => Promise<void>) => {
    setBusy(what);
    setProblem("");
    try {
      await action();
    } catch (err) {
      setProblem(reason(err, fallback));
    } finally {
      setBusy("");
    }
  };
  return { busy, problem, run };
}

export function ProviderSettings({ list, ...actions }: { list: ProviderList | null } & ProviderActions) {
  const [open, setOpen] = useState<string | null>(null);
  const [adding, setAdding] = useState(false);
  // A provider was added but its key was refused: its own panel says so, and takes another key.
  const [refused, setRefused] = useState<{ id: string; reason: string } | null>(null);
  if (!list) return null;
  const ready = (p: AiProvider) => p.available || Boolean(actions.sessionKeys[p.id]);
  const ordered = [...list.providers].sort((a, b) => Number(ready(b)) - Number(ready(a)));
  return (
    <section aria-labelledby="providers-title">
      <h4 id="providers-title" className={settings.group}>AI providers</h4>
      <p className={settings.note}>
        Use any of them, or several.{" "}
        {actions.desktop
          ? "Windows keeps your keys encrypted for your account; a saved key is never shown again."
          : "A key you enter here is used until this page closes. It is not saved."}
      </p>
      <ul className={styles.list}>
        {ordered.map((p) => (
          <li key={p.id} className={styles.item}>
            <button type="button" className={styles.head} aria-expanded={open === p.id} onClick={() => setOpen(open === p.id ? null : p.id)}>
              <span className={styles.name}>{p.name}</span>
              <span className={ready(p) ? styles.ready : styles.status}>{ready(p) ? "Ready" : "Not set up"}</span>
              <ChevronDown className={styles.chevron} aria-hidden="true" />
            </button>
            {open === p.id && <ProviderPanel provider={p} editable={list.editable} refused={refused?.id === p.id ? refused.reason : ""} {...actions}
              onKey={async (provider, key) => {
                await actions.onKey(provider, key);
                setRefused(null);
              }} />}
          </li>
        ))}
      </ul>
      {list.editable && (adding ? (
        <NewProviderForm {...actions} onClose={(id, reason) => {
          setAdding(false);
          setRefused(id && reason ? { id, reason } : null);
          if (id) setOpen(id);
        }} />
      ) : (
        <button type="button" className={`btn ${styles.add}`} onClick={() => setAdding(true)}>Add another provider</button>
      ))}
    </section>
  );
}

function ProviderPanel({ provider: p, editable, refused, backendUrl, authHeaders, desktop, sessionKeys, onKey, onChanged }:
  { provider: AiProvider; editable: boolean; refused: string } & ProviderActions) {
  const id = useId();
  const [key, setKey] = useState("");
  const { busy, problem, run } = useAction(refused);
  const sessionKey = sessionKeys[p.id];
  const saved = desktop ? p.available && !p.key_from_environment : Boolean(sessionKey);
  const usable = p.available || Boolean(sessionKey) || !p.needs_key;

  return (
    <div className={styles.panel}>
      {p.note && <p className={settings.note}>{p.note}</p>}
      {p.base_url && <p className={settings.note}>Address: <span className={styles.address}>{p.base_url}</span></p>}
      {!p.local && (
        <form
          onSubmit={(e) => {
            e.preventDefault();
            if (key.trim()) void run("key", "The key could not be saved", async () => {
              await onKey(p, key.trim());
              setKey("");
            });
          }}
        >
          <label htmlFor={`${id}-key`} className={styles.label}>API key</label>
          <div className={styles.line}>
            <input id={`${id}-key`} className="field" type="password" autoComplete="off" spellCheck={false} value={key}
              placeholder={saved ? (desktop ? "Saved. Type to replace" : "In use. Type to replace") : p.key_from_environment ? "Found on this computer" : p.available ? "The server has a key" : "Paste the key"}
              onChange={(e) => setKey(e.target.value)} />
            {saved && !key.trim() ? (
              <button type="button" className="btn" disabled={busy !== ""} aria-label={`Remove the ${p.name} key`}
                onClick={async () => {
                  if (desktop && !(await askConfirm({ title: `Remove the ${p.name} key?`, detail: "Tribos cannot show it again. You need it, or a new one, to use this provider later.", confirmLabel: "Remove key" }))) return;
                  void run("key", "The key could not be removed", () => onKey(p, ""));
                }}>Remove</button>
            ) : (
              <button type="submit" className="btn btn-primary" disabled={busy !== "" || !key.trim()} aria-label={`Save the ${p.name} key`}>
                {busy === "key" ? "Checking…" : "Save key"}
              </button>
            )}
          </div>
          {p.key_url && !saved && (
            <a className={styles.link} href={p.key_url} target="_blank" rel="noreferrer">Get a key from {p.name}</a>
          )}
          {p.key_from_environment && (
            <p className={styles.hint}>This key comes from the Windows environment variable <code>{p.key_env}</code>. It was not saved in Tribos.</p>
          )}
          {!desktop && editable && (
            <p className={styles.hint}>To keep a key, set <code>{p.key_env}</code> on the server.</p>
          )}
        </form>
      )}
      {editable && usable && (
        <ModelPicker key={p.models.map((m) => m.id).join("\n")} provider={p}
          load={() => loadModels(backendUrl, authHeaders, p.id, sessionKey)}
          save={async (models) => {
            await chooseModels(backendUrl, authHeaders, p.id, models);
            await onChanged(p.id);
          }} />
      )}
      {!editable && p.models.length > 0 && <p className={styles.hint}>Models: {p.models.map((m) => m.name).join(", ")}</p>}
      {p.custom && editable && (
        <button type="button" className="btn btn-danger" disabled={busy !== ""}
          onClick={async () => {
            if (!(await askConfirm({ title: `Remove ${p.name}?`, detail: "Its address, its models and its key are deleted.", confirmLabel: "Remove provider" }))) return;
            void run("remove", "The provider could not be removed", async () => {
              if (saved) await onKey(p, "");
              await removeProvider(backendUrl, authHeaders, p.id);
              await onChanged(p.id);
            });
          }}>
          Remove {p.name}
        </button>
      )}
      {problem && <div className="settings-field-error" role="alert">{problem}</div>}
    </div>
  );
}

/** The models offered in the list above: those chosen now, plus the provider's own list once it is loaded. */
function ModelPicker({ provider, load, save }: {
  provider: AiProvider;
  load: () => Promise<ProviderModel[]>;
  save: (models: string[]) => Promise<void>;
}) {
  const id = useId();
  const [chosen, setChosen] = useState<string[]>(() => provider.models.map((m) => m.id));
  const [served, setServed] = useState<ProviderModel[] | null>(null);
  const [filter, setFilter] = useState("");
  const [typed, setTyped] = useState("");
  const { busy, problem, run } = useAction();
  const known = new Map([...provider.models, ...(served ?? [])].map((m) => [m.id, m.name]));
  const rows = [...new Set([...chosen, ...known.keys()])];
  const words = filter.trim().toLowerCase();
  const shown = words ? rows.filter((m) => `${m} ${known.get(m) ?? ""}`.toLowerCase().includes(words)) : rows;
  const changed = chosen.join("\n") !== provider.models.map((m) => m.id).join("\n");
  const toggle = (model: string) => setChosen((c) => (c.includes(model) ? c.filter((m) => m !== model) : [...c, model]));

  return (
    <fieldset className={styles.models}>
      <legend className={styles.label}>Models to choose from</legend>
      {rows.length > 12 && (
        <input className="field" type="search" placeholder="Find a model" aria-label={`Find a ${provider.name} model`} value={filter}
          onChange={(e) => setFilter(e.target.value)} />
      )}
      {rows.length > 0 && (
        <ul className={styles.choices}>
          {shown.map((m) => (
            <li key={m}>
              <label className={styles.choice}>
                <input type="checkbox" checked={chosen.includes(m)} onChange={() => toggle(m)} />
                <span>{known.get(m) ?? m}</span>
                {known.get(m) && known.get(m) !== m && <span className={styles.modelId}>{m}</span>}
              </label>
            </li>
          ))}
          {shown.length === 0 && <li className={styles.hint}>No model matches.</li>}
        </ul>
      )}
      {served && served.length === 0 && <p className={styles.hint}>{provider.name} listed no chat models. Type a model id instead.</p>}
      <div className={styles.line}>
        <input id={`${id}-typed`} className="field" placeholder="Add a model by its id" aria-label={`Add a ${provider.name} model by its id`}
          spellCheck={false} autoComplete="off" value={typed} onChange={(e) => setTyped(e.target.value)} />
        <button type="button" className="btn" disabled={busy !== "" || !typed.trim()}
          onClick={() => void run("add", "The model could not be added", async () => {
            const models = [...new Set([...chosen, typed.trim()])];
            await save(models);
            setChosen(models);
            setTyped("");
          })}>{busy === "add" ? "Adding…" : "Add"}</button>
      </div>
      <div className={settings.buttons}>
        <button type="button" className="btn" disabled={busy !== ""}
          onClick={() => void run("load", "The model list could not be loaded", async () => setServed(await load()))}>
          {busy === "load" ? "Loading…" : served ? "Load again" : "Load all models"}
        </button>
        <button type="button" className="btn btn-primary" disabled={busy !== "" || !changed}
          onClick={() => void run("save", "The models could not be saved", () => save(chosen))}>
          {busy === "save" ? "Saving…" : "Save models"}
        </button>
      </div>
      {problem && <div className="settings-field-error" role="alert">{problem}</div>}
    </fieldset>
  );
}

function NewProviderForm({ backendUrl, authHeaders, onKey, onChanged, onClose }: ProviderActions & { onClose: (id?: string, reason?: string) => void }) {
  const id = useId();
  const [name, setName] = useState("");
  const [url, setUrl] = useState("");
  const [key, setKey] = useState("");
  const { busy, problem, run } = useAction();
  return (
    <form className={styles.form} aria-labelledby={`${id}-title`}
      onSubmit={(e) => {
        e.preventDefault();
        void run("add", "The provider could not be added", async () => {
          const made = await addProvider(backendUrl, authHeaders, { name: name.trim(), base_url: url.trim(), models: [], needs_key: key.trim() !== "" });
          // It exists now, even when its key could not be saved: adding it again would make a second one.
          let refused = "";
          if (key.trim()) await onKey(made, key.trim()).catch((err) => { refused = reason(err, "The key could not be saved"); });
          await onChanged(made.id);
          onClose(made.id, refused);
        });
      }}
    >
      <h5 id={`${id}-title`} className={styles.formTitle}>Add another provider</h5>
      <p className={settings.note}>Any service or server with an OpenAI-compatible API.</p>
      <label htmlFor={`${id}-name`} className={styles.label}>Name</label>
      <input id={`${id}-name`} className="field" value={name} maxLength={60} autoComplete="off" onChange={(e) => setName(e.target.value)} />
      <label htmlFor={`${id}-url`} className={styles.label}>API address</label>
      <input id={`${id}-url`} className="field" value={url} maxLength={300} placeholder="https://api.example.com/v1" inputMode="url"
        spellCheck={false} autoComplete="off" onChange={(e) => setUrl(e.target.value)} />
      <label htmlFor={`${id}-key`} className={styles.label}>API key</label>
      <input id={`${id}-key`} className="field" type="password" value={key} placeholder="Leave empty if it needs none" spellCheck={false}
        autoComplete="off" onChange={(e) => setKey(e.target.value)} />
      <div className={settings.buttons}>
        <button type="submit" className="btn btn-primary" disabled={busy !== "" || !name.trim() || !url.trim()}>
          {busy ? "Adding…" : "Add provider"}
        </button>
        <button type="button" className="btn" disabled={busy !== ""} onClick={() => onClose()}>Cancel</button>
      </div>
      {problem && <div className="settings-field-error" role="alert">{problem}</div>}
    </form>
  );
}
