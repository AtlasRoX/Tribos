"use client";

// What the Settings dialog shows: general, AI model, answers, and this app (Windows) or the connection (browser). The
// values and their setters belong to the page.

import type { AuthHeaders } from "@/services/apiClient";
import type { AgentOptionsSettings as AgentOptionsState } from "@/types/agentic";
import type { BackendHealth, ModelInfo } from "@/types/api";
import { AgentOptionsSettings } from "@/components/agentic/AgentOptionsSettings";
import { DesktopEngine, DesktopKeys } from "@/components/DesktopSettings";
import { ProviderSettings } from "@/components/providers/ProviderSettings";
import { setFinishNotice } from "@/lib/finishNotice";
import { isUsable, modelGroups, type SessionKeys } from "@/lib/models";
import type { HistoryMode, HistoryPrefs } from "@/services/localStorageService";
import type { AiProvider, ProviderList } from "@/services/providerService";
import { Segmented, SettingRow, SwitchRow, type SettingsSection } from "./SettingsDialog";
import settingsStyles from "./Settings.module.css";

interface PageSettings {
  desktop: boolean;
  theme: "dark" | "light";
  toggleTheme: () => void;
  notifyOnFinish: boolean;
  setNotifyOnFinish: (on: boolean) => void;
  showDetails: boolean;
  toggleShowDetails: (next: boolean) => void;
  localStorageStats: { usedKb: number; threadCount: number; isQuotaHealthy: boolean };
  historyPrefs: HistoryPrefs;
  changeHistoryPrefs: (next: Partial<HistoryPrefs>) => Promise<void>;
  handleClearAllLocalHistory: () => Promise<void>;
  modelInfo: ModelInfo | undefined;
  modelInUse: string;
  /** No provider is set up and the user chose no model. */
  noModel: boolean;
  availableModels: ModelInfo[];
  chooseModel: (model: string) => void;
  providerList: ProviderList | null;
  readyProviders: AiProvider[];
  sessionKeys: SessionKeys;
  saveProviderKey: (provider: AiProvider, key: string) => Promise<void>;
  providerChanged: (providerId: string, keys?: SessionKeys) => Promise<ModelInfo[]>;
  backendUrl: string;
  authHeaders: AuthHeaders;
  onKeysChanged: () => void;
  agentOptions: AgentOptionsState;
  updateAgentOptions: (next: AgentOptionsState) => void;
  isAgenticFramework: boolean;
  connectDesktop: () => Promise<void>;
  backendHealth: BackendHealth | null;
  backendHealthError: string | null;
  authProblem: string | null;
  backendUrlDraft: string;
  setBackendUrlDraft: (value: string) => void;
  backendUrlError: string | null;
  setBackendUrlError: (value: string | null) => void;
  commitBackendUrl: () => void;
  authToken: string;
  authTokenDraft: string;
  setAuthTokenDraft: (value: string) => void;
  updateAuthToken: (value: string) => void;
  rememberAuthToken: boolean;
  updateRememberAuthToken: (remember: boolean) => void;
}

export function pageSettings({
  desktop, theme, toggleTheme, notifyOnFinish, setNotifyOnFinish, showDetails, toggleShowDetails, localStorageStats,
  historyPrefs, changeHistoryPrefs, handleClearAllLocalHistory, modelInfo, modelInUse, noModel, availableModels, chooseModel,
  providerList, readyProviders, sessionKeys, saveProviderKey, providerChanged, backendUrl, authHeaders, onKeysChanged,
  agentOptions, updateAgentOptions, isAgenticFramework, connectDesktop, backendHealth, backendHealthError, authProblem,
  backendUrlDraft, setBackendUrlDraft, backendUrlError, setBackendUrlError, commitBackendUrl, authToken, authTokenDraft,
  setAuthTokenDraft, updateAuthToken, rememberAuthToken, updateRememberAuthToken,
}: PageSettings): SettingsSection[] {
  const connectionStatus = (
    <SettingRow
      label="Status"
      hint={
        <span aria-live="polite">
          {backendHealthError
            ? `${desktop ? "The engine" : "The server"} does not answer (${backendHealthError}).`
            : !backendHealth
              ? "Checking…"
              : authProblem
                ? authProblem
                : [
                    desktop ? "The engine is running." : "Connected.",
                    !desktop && (backendHealth.auth?.mode === "disabled" ? "No token is needed (local development)." : "An access token is needed."),
                    providerList && (readyProviders.length ? `AI providers ready: ${readyProviders.map((p) => p.name).join(", ")}.` : "No AI provider is set up."),
                  ]
                    .filter(Boolean)
                    .join(" ")}
        </span>
      }
    >
      {() => null}
    </SettingRow>
  );
  return [
    {
      id: "general",
      label: "General",
      content: (
        <>
          <SettingRow label="Appearance">
            {() => (
              <Segmented label="Appearance" value={theme} options={[{ value: "light", label: "Light" }, { value: "dark", label: "Dark" }]}
                onChange={(next) => next !== theme && toggleTheme()} />
            )}
          </SettingRow>
          <SwitchRow label="Tell me when an answer is ready" hint="A sound and a notification, when Tribos is in the background."
            checked={notifyOnFinish}
            onChange={(on) => {
              setNotifyOnFinish(on);
              void setFinishNotice(on);
            }}
          />
          <SwitchRow label="Show research details" hint="Under every answer: the evidence, each check, the solver results and the steps taken."
            checked={showDetails} onChange={toggleShowDetails} />
          <h4 className={settingsStyles.group}>Chats</h4>
          <p className={settingsStyles.note}>
            {localStorageStats.threadCount} {localStorageStats.threadCount === 1 ? "chat" : "chats"} saved on this device,{" "}
            {localStorageStats.usedKb} KB, not encrypted.
            {!localStorageStats.isQuotaHealthy && " Storage is almost full: delete old chats or keep them for a shorter time."}
          </p>
          <SettingRow label="Keep chats">
            {({ id }) => (
              <select id={id} className="field" value={historyPrefs.mode}
                onChange={(e) => void changeHistoryPrefs({ mode: e.target.value as HistoryMode })}>
                <option value="device">On this device</option>
                <option value="session">{desktop ? "Until Tribos closes" : "Until the browser closes"}</option>
                <option value="off">Don&apos;t keep them</option>
              </select>
            )}
          </SettingRow>
          <SettingRow label="Delete a chat after" hint="Pinned chats and chats in a project are never deleted this way.">
            {({ id }) => (
              <select id={id} className="field" value={String(historyPrefs.retentionDays)} disabled={historyPrefs.mode === "off"}
                onChange={(e) => void changeHistoryPrefs({ retentionDays: Number(e.target.value) })}>
                <option value="1">1 day without a new message</option>
                <option value="7">7 days without a new message</option>
                <option value="30">30 days without a new message</option>
                <option value="90">90 days without a new message</option>
                <option value="0">Never</option>
              </select>
            )}
          </SettingRow>
          <SettingRow label="Delete all chats" hint="Removes every chat from this device. What Tribos remembers is kept in Memory.">
            {({ id }) => <button id={id} type="button" className="btn btn-danger" onClick={handleClearAllLocalHistory}>Delete all chats</button>}
          </SettingRow>
        </>
      ),
    },
    {
      id: "model",
      label: "AI model",
      content: (
        <>
          <SettingRow label="Model" hint={noModel ? undefined : modelInfo?.description} stacked>
            {({ id }) => (
              <select id={id} className="field" value={noModel ? "" : modelInUse} onChange={(e) => chooseModel(e.target.value)}>
                {noModel && <option value="">None yet: set up a provider below</option>}
                {!modelInfo && <option value={modelInUse}>{modelInUse || "The server's default"}</option>}
                {modelGroups(availableModels, sessionKeys, noModel ? "" : modelInUse).map((g) => (
                  <optgroup key={g.provider} label={g.label}>
                    {g.models.map((m) => (
                      <option key={m.id} value={m.id}>{m.name || m.id}{isUsable(m, sessionKeys) ? "" : " (needs a key)"}</option>
                    ))}
                  </optgroup>
                ))}
              </select>
            )}
          </SettingRow>
          <ProviderSettings list={providerList} backendUrl={backendUrl} authHeaders={authHeaders} desktop={desktop} sessionKeys={sessionKeys}
            onKey={saveProviderKey} onChanged={providerChanged} />
          {desktop && <DesktopKeys onKeysChanged={onKeysChanged} />}
        </>
      ),
    },
    {
      id: "answers",
      label: "Answers",
      content: <AgentOptionsSettings value={agentOptions} onChange={updateAgentOptions} agentic={isAgenticFramework} />,
    },
    desktop
      ? {
          id: "app",
          label: "This app",
          content: (
            <>
              <DesktopEngine onRestarted={connectDesktop} />
              {connectionStatus}
            </>
          ),
        }
      : {
          id: "connection",
          label: "Connection",
          content: (
            <>
              <SettingRow label="Server address" stacked>
                {({ id }) => (
                  <>
                    <input
                      id={id}
                      type="url"
                      inputMode="url"
                      className="field"
                      value={backendUrlDraft}
                      onChange={(e) => {
                        setBackendUrlDraft(e.target.value);
                        setBackendUrlError(null);
                      }}
                      onBlur={commitBackendUrl}
                      onKeyDown={(e) => {
                        if (e.key === "Enter") commitBackendUrl();
                      }}
                      aria-invalid={backendUrlError ? true : undefined}
                      aria-describedby={backendUrlError ? "settings-backend-url-error" : undefined}
                    />
                    {backendUrlError && (
                      <div id="settings-backend-url-error" className="settings-field-error" role="alert">{backendUrlError}</div>
                    )}
                  </>
                )}
              </SettingRow>
              <SettingRow label="Access token" stacked
                hint={
                  rememberAuthToken
                    ? "Issued by whoever runs your Tribos server. Kept in this browser until you clear it, so use only a device you trust."
                    : "Issued by whoever runs your Tribos server. Forgotten when this tab is closed."
                }
              >
                {({ id, hintId }) => (
                  <>
                    <input
                      id={id}
                      type="password"
                      autoComplete="off"
                      className="field"
                      value={authTokenDraft}
                      onChange={(e) => setAuthTokenDraft(e.target.value.trim())}
                      onBlur={() => {
                        if (authTokenDraft !== authToken) updateAuthToken(authTokenDraft);
                      }}
                      onKeyDown={(e) => {
                        if (e.key === "Enter" && authTokenDraft !== authToken) updateAuthToken(authTokenDraft);
                      }}
                      aria-describedby={hintId}
                    />
                    <label className={settingsStyles.checkLine}>
                      <input type="checkbox" checked={rememberAuthToken} onChange={(e) => updateRememberAuthToken(e.target.checked)} />
                      Remember on this device
                    </label>
                  </>
                )}
              </SettingRow>
              {connectionStatus}
            </>
          ),
        },
  ];
}
