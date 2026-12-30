// Reads the list of models from the server.

import type { ModelInfo, ModelsResponse } from "@/types/api";
import { requestJson } from "./apiClient.ts";

/** The models on offer and the one the server uses by default. */
export async function readModels(backendUrl: string, signal?: AbortSignal): Promise<{ models: ModelInfo[]; fallback: string }> {
  const data = await requestJson<ModelsResponse | null>(`${backendUrl}/api/models`, { signal });
  const models = Array.isArray(data?.models) ? data.models : [];
  return {
    models: models.filter((m): m is ModelInfo => !!m && typeof m === "object" && typeof (m as { id?: unknown }).id === "string"),
    fallback: typeof data?.default === "string" ? data.default : "",
  };
}
