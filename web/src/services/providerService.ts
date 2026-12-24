// AI providers (app/backend/routers/providers.py): the built-in ones and those the user adds. Keys are never read back.

import { ApiError, jsonInit, requestJson, type AuthHeaders } from "./apiClient.ts";

export interface ProviderModel {
  id: string;
  name: string;
}

export interface AiProvider {
  id: string;
  name: string;
  /** Usable now without a key from this page. */
  available: boolean;
  needs_key: boolean;
  /** Runs on the user's own computer (Ollama, LM Studio). */
  local: boolean;
  /** Added by the user. */
  custom: boolean;
  base_url: string | null;
  /** The name its key is stored under. */
  key_env: string;
  /** Where to get a key; empty when unknown. */
  key_url: string;
  /** Windows app: the key was found in an environment variable, not saved in Tribos. */
  key_from_environment?: boolean;
  note: string;
  models: ProviderModel[];
}

export interface ProviderList {
  providers: AiProvider[];
  /** Whether this user may add providers and choose models. */
  editable: boolean;
}

export interface NewProvider {
  name: string;
  base_url: string;
  models: string[];
  needs_key: boolean;
}

const at = (backendUrl: string, id = "", tail = "") =>
  `${backendUrl}/api/providers${id ? `/${encodeURIComponent(id)}` : ""}${tail}`;

export const fetchProviders = (backendUrl: string, auth: AuthHeaders, signal?: AbortSignal) =>
  requestJson<ProviderList>(at(backendUrl), { headers: auth(), signal });

export const addProvider = (backendUrl: string, auth: AuthHeaders, provider: NewProvider) =>
  requestJson<AiProvider>(at(backendUrl), jsonInit("POST", provider, auth));

export const chooseModels = (backendUrl: string, auth: AuthHeaders, id: string, models: string[]) =>
  requestJson<AiProvider>(at(backendUrl, id), jsonInit("PATCH", { models }, auth));

export const removeProvider = (backendUrl: string, auth: AuthHeaders, id: string) =>
  requestJson<unknown>(at(backendUrl, id), { method: "DELETE", headers: auth() });

/** Asks the provider whether it accepts a key, before the key is kept. Only a refusal throws: when the provider cannot be
 *  reached or has no model list, the key may still be good. */
export async function checkKey(backendUrl: string, auth: AuthHeaders, id: string, apiKey: string): Promise<void> {
  try {
    await loadModels(backendUrl, auth, id, apiKey);
  } catch (err) {
    if (err instanceof ApiError && err.status === 400) throw new Error(err.detail || "The provider does not accept this key.");
  }
}

/** The models the provider serves now. Fails with the reason when the key or the address is wrong. */
export const loadModels = (backendUrl: string, auth: AuthHeaders, id: string, apiKey?: string) =>
  requestJson<{ models: ProviderModel[] }>(at(backendUrl, id, "/models"), jsonInit("POST", { api_key: apiKey || undefined }, auth))
    .then((r) => r.models);
