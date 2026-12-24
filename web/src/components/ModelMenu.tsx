"use client";

// Composer picker for the AI model of the next question: which one is in use, the others, and a field to add one by id.

import React, { useEffect, useId, useRef, useState } from "react";
import { Check, ChevronDown, Cpu } from "lucide-react";
import { modelLabel, type ModelGroup } from "@/lib/models";
import { ApiError, errorMessage } from "@/services/apiClient";
import type { AiProvider, ProviderModel } from "@/services/providerService";
import menu from "./EffortControl.module.css";
import styles from "./ModelMenu.module.css";

export interface ModelMenuProps {
  groups: ModelGroup[];
  /** The model in use; "" when none is set up yet. */
  current: string;
  onChoose: (modelId: string) => void;
  /** Providers a model can be added to: the ones that are set up. Empty where the server decides. */
  providers: AiProvider[];
  /** Adds a model to a provider and uses it. */
  onAdd: (provider: AiProvider, modelId: string) => Promise<void>;
  /** The ids a provider serves, as suggestions. */
  loadModels: (provider: AiProvider) => Promise<ProviderModel[]>;
  onOpenSettings: () => void;
}

export function ModelMenu({ groups, current, onChoose, providers, onAdd, loadModels, onOpenSettings }: ModelMenuProps) {
  const [isOpen, setIsOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const menuRef = useRef<HTMLDivElement>(null);
  const model = groups.flatMap((g) => g.models).find((m) => m.id === current);
  const label = current ? modelLabel(model ?? { id: current }) : "Choose a model";

  const close = (returnFocus: boolean) => {
    setIsOpen(false);
    if (returnFocus) triggerRef.current?.focus();
  };

  useEffect(() => {
    if (!isOpen) return;
    menuRef.current?.scrollIntoView({ block: "nearest" });
    menuRef.current?.querySelector<HTMLElement>('[aria-selected="true"], [role="option"], input, button')?.focus();
    const handleDown = (e: MouseEvent) => {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) close(false);
    };
    const handleKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      e.preventDefault();
      close(true);
    };
    document.addEventListener("mousedown", handleDown);
    document.addEventListener("keydown", handleKey);
    return () => {
      document.removeEventListener("mousedown", handleDown);
      document.removeEventListener("keydown", handleKey);
    };
  }, [isOpen]);

  const handleListKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (!["ArrowDown", "ArrowUp", "Home", "End"].includes(e.key)) return;
    const items = Array.from(e.currentTarget.querySelectorAll<HTMLButtonElement>('[role="option"]'));
    if (!items.length) return;
    e.preventDefault();
    const at = items.indexOf(document.activeElement as HTMLButtonElement);
    const next = e.key === "Home" ? 0 : e.key === "End" ? items.length - 1
      : (at + (e.key === "ArrowDown" ? 1 : -1) + items.length) % items.length;
    items[next].focus();
  };

  return (
    <div className={`${menu.root} ${styles.root}`} ref={rootRef}>
      <button ref={triggerRef} type="button" className={`${menu.trigger} ${styles.trigger}`} aria-haspopup="dialog" aria-expanded={isOpen}
        aria-label={current ? `AI model: ${label}. Change` : "Choose an AI model"} title={model?.id || "AI model"}
        onClick={() => (isOpen ? close(false) : setIsOpen(true))}>
        <Cpu className={styles.icon} aria-hidden="true" />
        <span className={`${menu.triggerText} ${styles.name}`}>{label}</span>
        <ChevronDown className={menu.triggerChevron} aria-hidden="true" />
      </button>
      {isOpen && (
        <div ref={menuRef} className={menu.menu} role="dialog" aria-label="AI model">
          {groups.length > 0 && (
            <div className={styles.models} role="listbox" aria-label="AI model" onKeyDown={handleListKeyDown}>
              {groups.map((g) => (
                <div key={g.provider} role="group" aria-label={g.label}>
                  <h3 className={`${menu.heading} ${styles.provider}`}>{g.label}</h3>
                  {g.models.map((m) => (
                    <button key={m.id} type="button" role="option" aria-selected={m.id === current} className={`${menu.item} ${styles.item}`}
                      title={m.id} onClick={() => {
                        onChoose(m.id);
                        close(true);
                      }}>
                      <span className={menu.itemTitle}>{modelLabel(m)}</span>
                      {m.id === current && <Check className={menu.check} aria-hidden="true" />}
                    </button>
                  ))}
                </div>
              ))}
            </div>
          )}
          {providers.length > 0 && <AddModel providers={providers} onAdd={onAdd} loadModels={loadModels} onDone={() => close(true)} />}
          <div className={styles.foot}>
            <button type="button" className={menu.guideLink} onClick={() => {
              close(false);
              onOpenSettings();
            }}>
              Providers and keys
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

function AddModel({ providers, onAdd, loadModels, onDone }: Pick<ModelMenuProps, "providers" | "onAdd" | "loadModels"> & { onDone: () => void }) {
  const id = useId();
  const [providerId, setProviderId] = useState("");
  const [typed, setTyped] = useState("");
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  const [served, setServed] = useState<Record<string, ProviderModel[]>>({});
  const provider = providers.find((p) => p.id === providerId) ?? providers[0];

  // Suggestions only: a provider without a model list still takes any id.
  const suggest = () => {
    if (served[provider.id]) return;
    setServed((s) => ({ ...s, [provider.id]: [] }));
    loadModels(provider).then((models) => setServed((s) => ({ ...s, [provider.id]: models })), () => undefined);
  };

  const add = async () => {
    if (!typed.trim() || busy) return;
    setBusy(true);
    setProblem("");
    try {
      await onAdd(provider, typed.trim());
      onDone();
    } catch (err) {
      setProblem(err instanceof ApiError && err.detail ? err.detail : errorMessage(err, "The model could not be added"));
      setBusy(false);
    }
  };

  // Not a form: the composer around it is one.
  return (
    <div className={styles.add} role="group" aria-labelledby={`${id}-title`}>
      <h3 id={`${id}-title`} className={menu.heading}>Add a model</h3>
      <select className="field" aria-label="Provider" value={provider.id} onChange={(e) => setProviderId(e.target.value)}>
        {providers.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
      </select>
      <div className={styles.line}>
        <input className="field" aria-label="Model id" placeholder="Model id" list={`${id}-served`} autoComplete="off" spellCheck={false}
          value={typed} onFocus={suggest} onChange={(e) => setTyped(e.target.value)}
          onKeyDown={(e) => {
            if (e.key !== "Enter") return;
            e.preventDefault();
            void add();
          }} />
        <datalist id={`${id}-served`}>
          {(served[provider.id] ?? []).map((m) => <option key={m.id} value={m.id}>{m.name !== m.id ? m.name : undefined}</option>)}
        </datalist>
        <button type="button" className="btn btn-primary" disabled={busy || !typed.trim()} onClick={() => void add()}>
          {busy ? "Adding…" : "Add and use"}
        </button>
      </div>
      {problem && <div className="settings-field-error" role="alert">{problem}</div>}
    </div>
  );
}
