"use client";

// What Tribos remembers (the Memory dialog): loading, searching, and forgetting one chat or everything.

import { useEffect, useState, type FormEvent } from "react";
import { pushAlert } from "@/lib/alerts";
import { askConfirm } from "@/lib/confirm";
import { ApiError, apiFetch, errorMessage, jsonInit, requestJson, type AuthHeaders, type RequestOptions } from "@/services/apiClient";
import type { MemoryEntitiesResponse, MemoryEntity, MemorySearchResponse, MemorySearchResult, MemoryStats } from "@/types/api";

interface Options {
  backendUrl: string;
  authToken: string;
  authHeaders: AuthHeaders;
  pageApi: RequestOptions;
  credentialsLoaded: boolean;
  /** The Memory dialog is on screen: it reads the memory again when it opens. */
  open: boolean;
  /** The chat that "Forget this chat" is about. */
  threadId: string;
}

export function useMemoryVault({ backendUrl, authToken, authHeaders, pageApi, credentialsLoaded, open, threadId }: Options) {
  const [memoryStats, setMemoryStats] = useState<MemoryStats | null>(null);
  const [memoryEntities, setMemoryEntities] = useState<MemoryEntity[]>([]);
  const [memorySearchQuery, setMemorySearchQuery] = useState("");
  const [memorySearchResults, setMemorySearchResults] = useState<MemorySearchResult[]>([]);
  const [isSearchingMemory, setIsSearchingMemory] = useState(false);
  const [memoryError, setMemoryError] = useState<string | null>(null);

  /** "<what> (status N)." for an HTTP failure, "<what>: <reason>." for a network failure. */
  const describeFailure = (what: string, err: unknown): string =>
    err instanceof ApiError && err.status > 0 ? `${what} (status ${err.status}).` : `${what}: ${errorMessage(err, "backend unreachable")}.`;

  const fetchMemoryVault = async () => {
    const [stats, entities] = await Promise.allSettled([
      requestJson<MemoryStats | null>(`${backendUrl}/api/memory/stats`, { headers: authHeaders() }, pageApi),
      requestJson<MemoryEntitiesResponse | null>(`${backendUrl}/api/memory/entities`, { headers: authHeaders() }, pageApi),
    ]);
    if (stats.status === "fulfilled") setMemoryStats(stats.value);
    if (entities.status === "fulfilled") setMemoryEntities(entities.value?.entities || []);
    const failed = stats.status === "rejected" ? stats.reason : entities.status === "rejected" ? entities.reason : null;
    setMemoryError(failed ? describeFailure("Memory could not be loaded", failed) : null);
  };

  useEffect(() => {
    if (!credentialsLoaded || !backendUrl) return; // the address and the token are not known yet
    fetchMemoryVault();
  }, [backendUrl, authToken, credentialsLoaded]);

  useEffect(() => {
    if (open) {
      fetchMemoryVault();
    }
  }, [open]);

  const handleSearchMemory = async (e: FormEvent) => {
    e.preventDefault();
    if (!memorySearchQuery.trim()) return;
    setIsSearchingMemory(true);
    try {
      const data = await requestJson<MemorySearchResponse | null>(
        `${backendUrl}/api/memory/search`,
        jsonInit("POST", { query: memorySearchQuery }, authHeaders),
        pageApi
      );
      setMemorySearchResults(data?.results || []);
      setMemoryError(null);
    } catch (err: unknown) {
      setMemoryError(describeFailure("Memory search failed", err));
    } finally {
      setIsSearchingMemory(false);
    }
  };

  /** Deletes one thread's server-side memory; returns whether the server confirmed it. */
  const deleteServerThreadMemory = async (id: string): Promise<boolean> => {
    try {
      await apiFetch(`${backendUrl}/api/memory/thread/${encodeURIComponent(id)}`, { method: "DELETE", headers: authHeaders() }, pageApi);
      return true;
    } catch (err: unknown) {
      setMemoryError(describeFailure("This chat was not forgotten", err));
      return false;
    }
  };

  const handleClearCurrentThreadMemory = async () => {
    if (!(await askConfirm({ title: "Forget what Tribos remembers from this chat?", detail: "This cannot be undone. The chat itself stays.", confirmLabel: "Forget this chat" }))) return;
    if (!(await deleteServerThreadMemory(threadId))) return; // reading the memory again would clear the message
    setMemoryError(null);
    pushAlert({ tone: "success", title: "This chat was forgotten" });
    fetchMemoryVault();
  };

  const handleClearAllMemory = async () => {
    if (!(await askConfirm({ title: "Forget everything Tribos remembers?", detail: "This cannot be undone. Your chats stay.", confirmLabel: "Forget everything" }))) return;
    try {
      await apiFetch(`${backendUrl}/api/memory/clear`, { method: "DELETE", headers: authHeaders() }, pageApi);
      setMemorySearchResults([]);
      setMemoryError(null);
      pushAlert({ tone: "success", title: "Tribos has forgotten everything" });
      fetchMemoryVault();
    } catch (err: unknown) {
      setMemoryError(describeFailure("Memory was not cleared", err));
    }
  };

  return {
    memoryStats, memoryEntities, memorySearchQuery, setMemorySearchQuery, memorySearchResults, setMemorySearchResults,
    isSearchingMemory, memoryError, fetchMemoryVault, handleSearchMemory, deleteServerThreadMemory,
    handleClearCurrentThreadMemory, handleClearAllMemory,
  };
}
