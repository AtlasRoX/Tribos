"use client";

// What the start page shows around the composer: the key field when no model is connected yet, and example questions.

import React, { useState } from "react";
import { errorMessage } from "@/services/apiClient";
import type { AiProvider } from "@/services/providerService";
import { soundHarmonic } from "./PluckedString";
import styles from "./Home.module.css";

const EXAMPLES: { kind: string; question: string }[] = [
  {
    kind: "Calculate",
    question: "A 3 m steel cantilever carries 5 kN at its tip. With E = 200 GPa and I = 8×10⁻⁶ m⁴, how far does the tip deflect?",
  },
  {
    kind: "Simulate",
    question: "Simulate a mass of 2 kg on a 100 N/m spring with 2.4 N·s/m damping, released from 5 cm. When does it settle?",
  },
  { kind: "Prove", question: "Prove that the square root of 2 is irrational." },
  { kind: "Look up", question: "What is the fine-structure constant, with its CODATA 2022 uncertainty?" },
];

/** Pointing at the n-th example lets the string above swing in n loops. */
const harmonic = (n: number) => ({
  onPointerEnter: () => soundHarmonic(n),
  onPointerLeave: () => soundHarmonic(null),
  onFocus: () => soundHarmonic(n),
  onBlur: () => soundHarmonic(null),
});

/** Example questions by kind. Choosing one fills the composer, so it can be changed before it is sent. */
export function HomeExamples({ onPick, onPhoto }: { onPick: (question: string) => void; onPhoto: () => void }) {
  return (
    <section className={styles.examples} aria-label="Example questions">
      <h2 className={styles.examplesTitle}>Try one of these</h2>
      <ul className={styles.exampleList}>
        {EXAMPLES.map((e, i) => (
          <li key={e.kind}>
            <button type="button" className={styles.example} onClick={() => onPick(e.question)} {...harmonic(i + 1)}>
              <span className={styles.exampleKind}>{e.kind}</span>
              <span>{e.question}</span>
            </button>
          </li>
        ))}
        <li>
          <button type="button" className={styles.example} onClick={onPhoto} {...harmonic(EXAMPLES.length + 1)}>
            <span className={styles.exampleKind}>Read a photo</span>
            <span>Choose a picture of a problem. You check what was read before it is sent.</span>
          </button>
        </li>
      </ul>
    </section>
  );
}

/** No provider is set up yet: the one thing to do before the first question, done here instead of in the settings. */
export function ConnectModel({ providers, desktop, onSave, onMore }: {
  /** Providers that need only a key. */
  providers: AiProvider[];
  desktop: boolean;
  onSave: (provider: AiProvider, key: string) => Promise<void>;
  /** Opens the settings, for local models and providers that are not listed. */
  onMore: () => void;
}) {
  const [chosen, setChosen] = useState("");
  const provider = providers.find((p) => p.id === chosen) ?? providers[0];
  const [key, setKey] = useState("");
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  return (
    <form
      className={styles.connect}
      onSubmit={async (e) => {
        e.preventDefault();
        if (!key.trim() || !provider) return;
        setBusy(true);
        setProblem(null);
        try {
          await onSave(provider, key.trim());
          setKey("");
        } catch (err) {
          setProblem(errorMessage(err, "The key could not be saved"));
        } finally {
          setBusy(false);
        }
      }}
    >
      <h2 className={styles.connectTitle}>Connect an AI provider to start</h2>
      <p id="connect-model-note" className={styles.connectNote}>
        Tribos sends your questions to the provider you choose.{" "}
        {desktop ? "Windows keeps the key encrypted on this PC." : "The key is used until this page closes."}
      </p>
      <div className={styles.connectRow}>
        <select className={`field ${styles.connectProvider}`} aria-label="AI provider" value={provider?.id ?? ""}
          onChange={(e) => setChosen(e.target.value)}>
          {providers.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
        </select>
        <input
          id="connect-model-key"
          className="field"
          type="password"
          autoComplete="off"
          spellCheck={false}
          placeholder="Paste the API key"
          aria-label={`${provider?.name ?? "Provider"} API key`}
          value={key}
          onChange={(e) => setKey(e.target.value)}
          aria-describedby="connect-model-note"
        />
        <button type="submit" className="btn btn-primary" disabled={busy || !key.trim()}>{busy ? "Checking…" : "Save key"}</button>
      </div>
      <button type="button" className={styles.connectMore} onClick={onMore}>Use a local model or another provider</button>
      {problem && <div className="settings-field-error" role="alert">{problem}</div>}
    </form>
  );
}
