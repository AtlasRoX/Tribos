// Which model a question goes to, and with whose key. A key typed on the page belongs to one AI provider and is only
// ever sent with a model of that provider.

import type { ModelInfo } from "../types/api.ts";

/** Keys typed on this page, by provider id. Kept in memory only: they are gone when the page closes. */
export type SessionKeys = Readonly<Record<string, string>>;

export const NO_KEYS: SessionKeys = {};

/** The model in use: the user's choice, else the one the server offers as its default. */
export function activeModel(chosen: string, serverDefault: string): string {
  return chosen || serverDefault;
}

export function providerOf(models: readonly ModelInfo[], modelId: string): string | undefined {
  return models.find((m) => m.id === modelId)?.provider;
}

/** Whether a model can answer now: its provider is set up on the server, or a key for it was typed here. Servers
 *  before provider support send no `available`; their models count as usable. */
export function isUsable(model: ModelInfo, keys: SessionKeys): boolean {
  return model.available !== false || Boolean(model.provider && keys[model.provider]);
}

/** The key to send with a question to this model, or undefined to use the server's. */
export function keyFor(models: readonly ModelInfo[], modelId: string, keys: SessionKeys): string | undefined {
  const provider = providerOf(models, modelId);
  return (provider && keys[provider]) || undefined;
}

export interface ModelGroup {
  provider: string;
  label: string;
  models: ModelInfo[];
}

/** The model menu: usable models by provider, and the one in use even when it is not usable. */
export function modelGroups(models: readonly ModelInfo[], keys: SessionKeys, current: string): ModelGroup[] {
  const groups = new Map<string, ModelGroup>();
  for (const m of models) {
    if (!isUsable(m, keys) && m.id !== current) continue;
    const provider = m.provider ?? "";
    const group = groups.get(provider) ?? { provider, label: m.provider_name || provider || "Models", models: [] };
    group.models.push(m);
    groups.set(provider, group);
  }
  return [...groups.values()];
}

/** What to call a model: its name, or the last part of an id such as "nvidia/nemotron-3.5". */
export function modelLabel(model: Pick<ModelInfo, "id"> & { name?: string }): string {
  const name = model.name || model.id;
  return name.split("/").pop() || name;
}

/** The id under which the server offers a provider's model: some carry the provider in front ("groq:llama-3"). */
export function offeredId(models: readonly ModelInfo[], provider: string, model: string): string | undefined {
  return models.find((m) => m.provider === provider && (m.id === model || m.id === `${provider}:${model}`))?.id;
}

/** The user's choice after they set up or changed a provider. A model they chose stays while it works. Without a choice
 *  the provider they just set up is used, not one that happens to have a key on this computer. "": the server's default. */
export function modelAfterSetup(models: readonly ModelInfo[], keys: SessionKeys, chosen: string, provider: string): string {
  const now = models.find((m) => m.id === chosen);
  if (now && isUsable(now, keys)) return chosen;
  return models.find((m) => m.provider === provider && isUsable(m, keys))?.id ?? (now ? chosen : "");
}
