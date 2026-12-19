import { useCallback, useEffect, useMemo, useRef, useSyncExternalStore } from "react";
import { useRpc } from "../debug/use-rpc";
import {
  normalizeThoughtKey,
  normalizeToolFamily,
  stepTelemetryRpc,
  type ReasoningStepMetric,
  type StepTelemetryResponse,
  type ToolStepMetric,
} from "../../shared/step-telemetry-rpc";
import type { ToolCallView } from "../tools/classify";

type FetchStepTelemetry = (input: { agentId: string }) => Promise<StepTelemetryResponse>;

interface AgentTelemetrySlot {
  data: StepTelemetryResponse | null;
  inFlight: boolean;
  dirty: boolean;
  lastFetchedAt: number;
  timer: ReturnType<typeof setTimeout> | null;
  listeners: Set<() => void>;
  fetcher: FetchStepTelemetry | null;
}

const EMPTY_RESPONSE: StepTelemetryResponse | null = null;
const DEBOUNCE_MS = 650;
const MIN_REFRESH_GAP_MS = 1_500;
const REASONING_TIME_WINDOW_MS = 25_000;
const TOOL_TIME_WINDOW_MS = 30_000;

const slots = new Map<string, AgentTelemetrySlot>();

function getOrCreateSlot(agentId: string): AgentTelemetrySlot {
  let slot = slots.get(agentId);
  if (!slot) {
    slot = {
      data: null,
      inFlight: false,
      dirty: false,
      lastFetchedAt: 0,
      timer: null,
      listeners: new Set(),
      fetcher: null,
    };
    slots.set(agentId, slot);
  }
  return slot;
}

function publishSlot(slot: AgentTelemetrySlot): void {
  for (const listener of [...slot.listeners]) listener();
}

function sameTelemetry(a: StepTelemetryResponse | null, b: StepTelemetryResponse): boolean {
  if (!a) return false;
  if (a.available !== b.available) return false;
  if (a.reasoning.length !== b.reasoning.length || a.tools.length !== b.tools.length) return false;
  const lastRa = a.reasoning[a.reasoning.length - 1];
  const lastRb = b.reasoning[b.reasoning.length - 1];
  if (
    lastRa?.stepIndex !== lastRb?.stepIndex ||
    lastRa?.durationMs !== lastRb?.durationMs ||
    lastRa?.ttftMs !== lastRb?.ttftMs ||
    lastRa?.tps !== lastRb?.tps ||
    lastRa?.totalTokens !== lastRb?.totalTokens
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
  return true;
}

function runFetch(agentId: string): void {
  const slot = slots.get(agentId);
  if (!slot || !slot.fetcher) return;
  if (slot.data?.available === false) return;
  if (slot.inFlight) {
    slot.dirty = true;
    return;
  }
  slot.inFlight = true;
  slot.dirty = false;
  const fetcher = slot.fetcher;
  void fetcher({ agentId })
    .then((next) => {
      slot.lastFetchedAt = Date.now();
      if (!sameTelemetry(slot.data, next)) {
        slot.data = next;
        publishSlot(slot);
      }
    })
    .catch(() => {
      slot.lastFetchedAt = Date.now();
    })
    .finally(() => {
      slot.inFlight = false;
      if (slot.dirty && slot.data?.available !== false) {
        slot.dirty = false;
        scheduleRefresh(agentId);
      }
    });
}

function scheduleRefresh(agentId: string, immediate = false): void {
  const slot = slots.get(agentId);
  if (!slot || slot.data?.available === false) return;
  if (immediate && !slot.inFlight) {
    if (slot.timer) {
      clearTimeout(slot.timer);
      slot.timer = null;
    }
    runFetch(agentId);
    return;
  }
  if (slot.timer) return;
  const elapsed = Date.now() - slot.lastFetchedAt;
  const delay = Math.max(DEBOUNCE_MS, MIN_REFRESH_GAP_MS - elapsed);
  slot.timer = setTimeout(() => {
    slot.timer = null;
    runFetch(agentId);
  }, delay);
}

/** Triggers a debounced telemetry refresh after a streaming thought or tool settles. */
export function notifyStepTelemetrySettled(agentId: string): void {
  const slot = slots.get(agentId);
  if (!slot || slot.data?.available === false) return;
  scheduleRefresh(agentId, false);
}

export function resetStepTelemetryStore(): void {
  for (const slot of slots.values()) {
    if (slot.timer) clearTimeout(slot.timer);
  }
  slots.clear();
}

function useAgentStepTelemetry(agentId: string): StepTelemetryResponse | null {
  const fetchTelemetry = useRpc(stepTelemetryRpc);
  const subscribe = useCallback(
    (onStoreChange: () => void) => {
      const slot = getOrCreateSlot(agentId);
      slot.fetcher = fetchTelemetry;
      slot.listeners.add(onStoreChange);
      if (!slot.data && !slot.inFlight) {
        scheduleRefresh(agentId, true);
      }
      return () => {
        slot.listeners.delete(onStoreChange);
      };
    },
    [agentId, fetchTelemetry],
  );
  const getSnapshot = useCallback(
    () => slots.get(agentId)?.data ?? EMPTY_RESPONSE,
    [agentId],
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
): { durationMs: number | null; ttftMs: number | null; tps: number | null; totalTokens: number | null } {
  if (!snapshot?.available || snapshot.reasoning.length === 0) {
    return { durationMs: null, ttftMs: null, tps: null, totalTokens: null };
  }
  const key = normalizeThoughtKey(text);
  const candidates = snapshot.reasoning;

  const toResult = (hit: ReasoningStepMetric) => ({
    durationMs: hit.durationMs > 0 ? hit.durationMs : null,
    ttftMs: hit.ttftMs != null && hit.ttftMs > 0 ? hit.ttftMs : null,
    tps: hit.tps,
    totalTokens: hit.totalTokens != null && hit.totalTokens > 0 ? hit.totalTokens : null,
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

  return { durationMs: null, ttftMs: null, tps: null, totalTokens: null };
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
): { durationMs: number | null; ttftMs: number | null; tps: number | null; totalTokens: number | null } {
  const snapshot = useAgentStepTelemetry(agentId);
  const wasStreamingRef = useRef(streaming);

  useEffect(() => {
    if (wasStreamingRef.current && !streaming) {
      notifyStepTelemetrySettled(agentId);
    }
    wasStreamingRef.current = streaming;
  }, [agentId, streaming]);

  const result = useMemo(
    () =>
      streaming
        ? { durationMs: null, ttftMs: null, tps: null, totalTokens: null }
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
      result.totalTokens === null &&
      !retriedRef.current
    ) {
      retriedRef.current = true;
      notifyStepTelemetrySettled(agentId);
    }
  }, [agentId, streaming, snapshot?.available, result.durationMs, result.ttftMs, result.tps, result.totalTokens]);

  return result;
}

export function useToolStepTelemetry(
  agentId: string,
  view: ToolCallView,
  timestampMs: number,
  running: boolean,
  callId?: string | null,
): number | null {
  const snapshot = useAgentStepTelemetry(agentId);
  const wasRunningRef = useRef(running);

  useEffect(() => {
    if (wasRunningRef.current && !running) {
      notifyStepTelemetrySettled(agentId);
    }
    wasRunningRef.current = running;
  }, [agentId, running]);

  const matched = useMemo(
    () => (running || view.durationMs !== undefined ? null : matchToolTelemetry(snapshot, view, timestampMs, callId)),
    [snapshot, view, timestampMs, running, callId],
  );

  const retriedRef = useRef(false);
  useEffect(() => {
    if (!running && view.durationMs === undefined && snapshot?.available && matched === null && !retriedRef.current) {
      retriedRef.current = true;
      notifyStepTelemetrySettled(agentId);
    }
  }, [agentId, running, view.durationMs, snapshot?.available, matched]);

  return matched;
}
