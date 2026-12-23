import { useCallback, useEffect, useMemo, useRef, useSyncExternalStore } from "react";
import { usePaseo } from "@getpaseo/plugin/client";
import { useRpc } from "../debug/use-rpc";
import {
  normalizeThoughtKey,
  normalizeToolFamily,
  stepTelemetryRpc,
  type ReasoningStepMetric,
  type StepModelInfo,
  type StepTelemetryResponse,
  type ToolStepMetric,
} from "../../shared/step-telemetry-rpc";
import type { ToolCallView } from "../tools/classify";

type FetchStepTelemetry = (input: { agentId: string }) => Promise<StepTelemetryResponse>;

interface AgentTelemetrySlot {
  data: StepTelemetryResponse | null;
  inFlight: boolean;
  dirty: boolean;
  failures: number;
  lastFetchedAt: number;
  timer: ReturnType<typeof setTimeout> | null;
  listeners: Set<() => void>;
  fetcher: FetchStepTelemetry | null;
}

const EMPTY_RESPONSE: StepTelemetryResponse | null = null;
const DEBOUNCE_MS = 650;
const MIN_REFRESH_GAP_MS = 1_500;
const ERROR_RETRY_BASE_MS = 1_500;
const ERROR_RETRY_MAX_MS = 30_000;
const MAX_ERROR_RETRIES = 5;
const REASONING_TIME_WINDOW_MS = 25_000;
const TOOL_TIME_WINDOW_MS = 30_000;

const DEFAULT_HOST_KEY = {};
const hostStores = new WeakMap<object, Map<string, AgentTelemetrySlot>>();
const allStores = new Set<Map<string, AgentTelemetrySlot>>();

function slotsFor(host: object | null | undefined): Map<string, AgentTelemetrySlot> {
  const key = host && typeof host === "object" ? host : DEFAULT_HOST_KEY;
  let store = hostStores.get(key);
  if (!store) {
    store = new Map<string, AgentTelemetrySlot>();
    hostStores.set(key, store);
    allStores.add(store);
  }
  return store;
}

function getOrCreateSlot(store: Map<string, AgentTelemetrySlot>, agentId: string): AgentTelemetrySlot {
  let slot = store.get(agentId);
  if (!slot) {
    slot = {
      data: null,
      inFlight: false,
      dirty: false,
      failures: 0,
      lastFetchedAt: 0,
      timer: null,
      listeners: new Set(),
      fetcher: null,
    };
    store.set(agentId, slot);
  }
  return slot;
}

function publishSlot(slot: AgentTelemetrySlot): void {
  for (const listener of [...slot.listeners]) listener();
}

function sameTelemetry(a: StepTelemetryResponse | null, b: StepTelemetryResponse): boolean {
  if (!a) return false;
  if (a.available !== b.available) return false;
  if (a.provider !== b.provider) return false;
  if (a.reasoning.length !== b.reasoning.length || a.tools.length !== b.tools.length) return false;
  if ((a.models?.length ?? 0) !== (b.models?.length ?? 0)) return false;
  const lastRa = a.reasoning[a.reasoning.length - 1];
  const lastRb = b.reasoning[b.reasoning.length - 1];
  if (
    lastRa?.stepIndex !== lastRb?.stepIndex ||
    lastRa?.durationMs !== lastRb?.durationMs ||
    lastRa?.ttftMs !== lastRb?.ttftMs ||
    lastRa?.tps !== lastRb?.tps ||
    lastRa?.outputTokens !== lastRb?.outputTokens
  ) {
    return false;
  }
  const lastTa = a.tools[a.tools.length - 1];
  const lastTb = b.tools[b.tools.length - 1];
  if (
    lastTa?.stepIndex !== lastTb?.stepIndex ||
    lastTa?.callId !== lastTb?.callId ||
    lastTa?.durationMs !== lastTb?.durationMs
  ) {
    return false;
  }
  const lastMa = a.models?.[a.models.length - 1];
  const lastMb = b.models?.[b.models.length - 1];
  if (
    lastMa?.at !== lastMb?.at ||
    lastMa?.model !== lastMb?.model ||
    lastMa?.modelLabel !== lastMb?.modelLabel ||
    lastMa?.thinkingOptionId !== lastMb?.thinkingOptionId
  ) {
    return false;
  }
  return true;
}

function runFetch(store: Map<string, AgentTelemetrySlot>, agentId: string): void {
  const slot = store.get(agentId);
  if (!slot || !slot.fetcher) return;
  if (slot.data?.available === false) return;
  if (slot.inFlight) {
    slot.dirty = true;
    return;
  }
  slot.inFlight = true;
  slot.dirty = false;
  const fetcher = slot.fetcher;
  let failed = false;
  void Promise.resolve()
    .then(() => fetcher({ agentId }))
    .then((next) => {
      slot.lastFetchedAt = Date.now();
      slot.failures = 0;
      if (!next || typeof next !== "object") return;
      if (!sameTelemetry(slot.data, next)) {
        slot.data = next;
        publishSlot(slot);
      }
    })
    .catch(() => {
      failed = true;
      slot.lastFetchedAt = Date.now();
      slot.failures += 1;
    })
    .finally(() => {
      slot.inFlight = false;
      if (slot.dirty && slot.data?.available !== false) {
        slot.dirty = false;
        scheduleRefresh(store, agentId);
      } else if (failed && slot.listeners.size > 0 && slot.failures <= MAX_ERROR_RETRIES && slot.data?.available !== false) {
        const retryDelay = Math.min(ERROR_RETRY_MAX_MS, ERROR_RETRY_BASE_MS * 2 ** (slot.failures - 1));
        scheduleRefresh(store, agentId, false, retryDelay);
      }
    });
}

function scheduleRefresh(
  store: Map<string, AgentTelemetrySlot>,
  agentId: string,
  immediate = false,
  minDelayMs?: number,
): void {
  const slot = store.get(agentId);
  if (!slot || slot.data?.available === false) return;
  if (immediate && !slot.inFlight) {
    if (slot.timer) {
      clearTimeout(slot.timer);
      slot.timer = null;
    }
    runFetch(store, agentId);
    return;
  }
  if (slot.timer) return;
  const elapsed = Date.now() - slot.lastFetchedAt;
  const delay = minDelayMs ?? Math.max(DEBOUNCE_MS, MIN_REFRESH_GAP_MS - elapsed);
  slot.timer = setTimeout(() => {
    slot.timer = null;
    runFetch(store, agentId);
  }, delay);
}

/** Triggers a debounced telemetry refresh after a streaming thought or tool settles. */
export function notifyStepTelemetrySettled(agentId: string, host?: object | null): void {
  if (host) {
    const store = slotsFor(host);
    const slot = store.get(agentId);
    if (!slot || slot.data?.available === false) return;
    slot.failures = 0;
    scheduleRefresh(store, agentId, false);
    return;
  }
  for (const store of allStores) {
    const slot = store.get(agentId);
    if (!slot || slot.data?.available === false) continue;
    slot.failures = 0;
    scheduleRefresh(store, agentId, false);
  }
}

export function resetStepTelemetryStore(): void {
  for (const store of allStores) {
    for (const slot of store.values()) {
      if (slot.timer) clearTimeout(slot.timer);
    }
    store.clear();
  }
  allStores.clear();
}

function useAgentStepTelemetry(agentId: string, enabled = true): StepTelemetryResponse | null {
  const host = usePaseo();
  const store = useMemo(() => slotsFor(host), [host]);
  const fetchTelemetry = useRpc(stepTelemetryRpc);
  const subscribe = useCallback(
    (onStoreChange: () => void) => {
      if (!enabled || !agentId) return () => {};
      const slot = getOrCreateSlot(store, agentId);
      const fetcherChanged = slot.fetcher !== fetchTelemetry;
      slot.fetcher = fetchTelemetry;
      slot.listeners.add(onStoreChange);
      if (fetcherChanged && !slot.data) {
        slot.failures = 0;
      }
      if (!slot.data && !slot.inFlight) {
        scheduleRefresh(store, agentId, true);
      }
      return () => {
        slot.listeners.delete(onStoreChange);
      };
    },
    [store, agentId, fetchTelemetry, enabled],
  );
  const getSnapshot = useCallback(
    () => (enabled && agentId ? store.get(agentId)?.data ?? EMPTY_RESPONSE : EMPTY_RESPONSE),
    [store, agentId, enabled],
  );
  return useSyncExternalStore(subscribe, getSnapshot, getSnapshot);
}

// --- Pure matchers --------------------------------------------------------

function timeDistance(timestampMs: number, startMs: number, endMs: number): number {
  if (timestampMs >= startMs && timestampMs <= endMs) return 0;
  return Math.min(Math.abs(timestampMs - startMs), Math.abs(timestampMs - endMs));
}

export function matchReasoningTelemetry(
  snapshot: StepTelemetryResponse | null,
  text: string,
  timestampMs: number,
): { durationMs: number | null; ttftMs: number | null; tps: number | null; outputTokens: number | null } {
  if (!snapshot?.available || snapshot.reasoning.length === 0) {
    return { durationMs: null, ttftMs: null, tps: null, outputTokens: null };
  }
  const key = normalizeThoughtKey(text);
  const candidates = snapshot.reasoning;

  const toResult = (hit: ReasoningStepMetric) => ({
    durationMs: hit.durationMs > 0 ? hit.durationMs : null,
    ttftMs: hit.ttftMs != null && hit.ttftMs > 0 ? hit.ttftMs : null,
    tps: hit.tps,
    outputTokens: hit.outputTokens > 0 ? hit.outputTokens : null,
  });

  if (key.length >= 12) {
    const exactMatches: ReasoningStepMetric[] = [];
    for (const item of candidates) {
      if (!item.thoughtKey) continue;
      if (item.thoughtKey === key || item.thoughtKey.startsWith(key) || key.startsWith(item.thoughtKey)) {
        exactMatches.push(item);
      }
    }
    if (exactMatches.length === 1) {
      return toResult(exactMatches[0]!);
    }
    if (exactMatches.length > 1) {
      let best = exactMatches[0]!;
      let bestDist = timeDistance(timestampMs, best.createdMs, best.finishedMs);
      for (let i = 1; i < exactMatches.length; i++) {
        const cur = exactMatches[i]!;
        const dist = timeDistance(timestampMs, cur.createdMs, cur.finishedMs);
        if (dist < bestDist) {
          best = cur;
          bestDist = dist;
        }
      }
      return toResult(best);
    }
  }

  // Fallback by timestamp proximity when transcript thought text is missing or truncated.
  if (Number.isFinite(timestampMs) && timestampMs > 0) {
    let best: ReasoningStepMetric | null = null;
    let bestDist = REASONING_TIME_WINDOW_MS + 1;
    for (const item of candidates) {
      if (item.createdMs <= 0 && item.finishedMs <= 0) continue;
      const dist = timeDistance(timestampMs, item.createdMs, item.finishedMs);
      if (dist < bestDist) {
        best = item;
        bestDist = dist;
      }
    }
    if (best && bestDist <= REASONING_TIME_WINDOW_MS) {
      return toResult(best);
    }
  }

  return { durationMs: null, ttftMs: null, tps: null, outputTokens: null };
}

function viewToolFamily(view: Pick<ToolCallView, "tool" | "name">): string {
  if (view.tool === "bash" || view.tool === "shell" || view.tool === "git") return "shell";
  if (view.tool === "read" || view.tool === "write" || view.tool === "edit" || view.tool === "search" || view.tool === "fetch" || view.tool === "mcp") {
    return view.tool;
  }
  return normalizeToolFamily(view.name);
}

function viewTargetHint(view: Pick<ToolCallView, "command" | "filePath" | "title" | "shell" | "search">): string {
  const raw =
    view.shell?.command ??
    view.command ??
    view.filePath ??
    view.search?.query ??
    view.title ??
    "";
  return raw.replace(/\s+/g, " ").trim().slice(0, 140).toLowerCase();
}

function targetOverlapScore(a: string, b: string): number {
  if (!a || !b) return 0;
  if (a === b) return 3;
  if (a.includes(b) || b.includes(a)) return 2;
  const aBase = a.split("/").pop() ?? "";
  const bBase = b.split("/").pop() ?? "";
  if (aBase.length >= 4 && aBase === bBase) return 1.5;
  const aHead = a.slice(0, 24);
  const bHead = b.slice(0, 24);
  if (aHead.length >= 8 && (b.includes(aHead) || a.includes(bHead))) return 1;
  return 0;
}

export function matchToolTelemetry(
  snapshot: StepTelemetryResponse | null,
  view: Pick<ToolCallView, "tool" | "name" | "command" | "filePath" | "title" | "shell" | "search">,
  timestampMs: number,
  callId?: string | null,
): number | null {
  if (!snapshot?.available || snapshot.tools.length === 0) return null;

  const trimmedCallId = typeof callId === "string" ? callId.trim() : "";
  if (trimmedCallId) {
    for (const item of snapshot.tools) {
      if (item.callId === trimmedCallId && item.durationMs >= 0) {
        return item.durationMs;
      }
    }
  }

  if (!Number.isFinite(timestampMs) || timestampMs <= 0) return null;

  const family = viewToolFamily(view);
  const hint = viewTargetHint(view);

  let best: ToolStepMetric | null = null;
  let bestScore = -Infinity;

  for (const item of snapshot.tools) {
    if (trimmedCallId && item.callId && item.callId !== trimmedCallId) continue;
    const dist = timeDistance(timestampMs, item.startedMs, item.completedMs);
    if (dist > TOOL_TIME_WINDOW_MS) continue;
    const familyMatch = item.family === family;
    if (!familyMatch && family !== "other" && item.family !== "other") continue;

    const overlap = targetOverlapScore(hint, item.targetHint);
    // Higher overlap wins; closer timestamp breaks ties.
    const score = (familyMatch ? 10 : 0) + overlap * 4 - dist / 5_000;
    if (score > bestScore) {
      bestScore = score;
      best = item;
    }
  }

  return best && best.durationMs >= 0 ? best.durationMs : null;
}

// --- React hooks ----------------------------------------------------------

export function useReasoningStepTelemetry(
  agentId: string,
  text: string,
  timestampMs: number,
  streaming: boolean,
): { durationMs: number | null; ttftMs: number | null; tps: number | null; outputTokens: number | null } {
  const host = usePaseo();
  const snapshot = useAgentStepTelemetry(agentId);
  const wasStreamingRef = useRef(streaming);

  useEffect(() => {
    if (wasStreamingRef.current && !streaming) {
      notifyStepTelemetrySettled(agentId, host);
    }
    wasStreamingRef.current = streaming;
  }, [agentId, host, streaming]);

  const result = useMemo(
    () =>
      streaming
        ? { durationMs: null, ttftMs: null, tps: null, outputTokens: null }
        : matchReasoningTelemetry(snapshot, text, timestampMs),
    [snapshot, text, timestampMs, streaming],
  );

  // If a completed reasoning item mounted before SQLite flushed, schedule one delayed refresh.
  const retriedRef = useRef(false);
  useEffect(() => {
    if (
      !streaming &&
      snapshot?.available &&
      result.durationMs === null &&
      result.ttftMs === null &&
      result.tps === null &&
      result.outputTokens === null &&
      !retriedRef.current
    ) {
      retriedRef.current = true;
      notifyStepTelemetrySettled(agentId, host);
    }
  }, [agentId, host, streaming, snapshot?.available, result.durationMs, result.ttftMs, result.tps, result.outputTokens]);

  return result;
}

export function matchReplyModelTelemetry(
  snapshot: StepTelemetryResponse | null,
  replyAtMs: number,
): {
  provider: string | null;
  model: string | null;
  modelLabel: string | null;
  thinkingOptionId: string | null | undefined;
} {
  const provider = snapshot?.provider ?? null;
  const models = snapshot?.available ? snapshot.models : undefined;
  if (!models?.length) {
    return { provider, model: null, modelLabel: null, thinkingOptionId: undefined };
  }

  let bestBefore: StepModelInfo | null = null;
  for (const entry of models) {
    if (entry.at > 0 && entry.at <= replyAtMs + 15_000) {
      if (!bestBefore || entry.at >= bestBefore.at) {
        bestBefore = entry;
      }
    }
  }
  let chosen = bestBefore;
  if (!chosen && Number.isFinite(replyAtMs) && replyAtMs > 0) {
    let bestDist = Infinity;
    for (const entry of models) {
      if (entry.at <= 0) continue;
      const dist = Math.abs(entry.at - replyAtMs);
      if (dist < bestDist) {
        bestDist = dist;
        chosen = entry;
      }
    }
  }
  if (!chosen) {
    chosen = models[models.length - 1]!;
  }
  return {
    provider,
    model: chosen.model,
    modelLabel: chosen.modelLabel ?? null,
    thinkingOptionId: chosen.thinkingOptionId,
  };
}

export function useSubagentReplyModel(
  agentId: string,
  replyAtMs: number,
  enabled: boolean,
): {
  provider: string | null;
  model: string | null;
  modelLabel: string | null;
  thinkingOptionId: string | null | undefined;
} {
  const snapshot = useAgentStepTelemetry(agentId, enabled);
  return useMemo(
    () =>
      enabled
        ? matchReplyModelTelemetry(snapshot, replyAtMs)
        : { provider: null, model: null, modelLabel: null, thinkingOptionId: undefined },
    [snapshot, replyAtMs, enabled],
  );
}

export function useToolStepTelemetry(
  agentId: string,
  view: ToolCallView,
  timestampMs: number,
  running: boolean,
  callId?: string | null,
): number | null {
  const host = usePaseo();
  const snapshot = useAgentStepTelemetry(agentId);
  const wasRunningRef = useRef(running);

  useEffect(() => {
    if (wasRunningRef.current && !running) {
      notifyStepTelemetrySettled(agentId, host);
    }
    wasRunningRef.current = running;
  }, [agentId, host, running]);

  const matched = useMemo(
    () => (running || view.durationMs !== undefined ? null : matchToolTelemetry(snapshot, view, timestampMs, callId)),
    [snapshot, view, timestampMs, running, callId],
  );

  const retriedRef = useRef(false);
  useEffect(() => {
    if (!running && view.durationMs === undefined && snapshot?.available && matched === null && !retriedRef.current) {
      retriedRef.current = true;
      notifyStepTelemetrySettled(agentId, host);
    }
  }, [agentId, host, running, view.durationMs, snapshot?.available, matched]);

  return matched;
}
