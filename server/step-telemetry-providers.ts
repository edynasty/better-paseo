import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { homedir } from "node:os";
import { isAbsolute, join, resolve } from "node:path";
import {
  normalizeThoughtKey,
  normalizeToolFamily,
  parseProviderSubagentAgentId,
  type ReasoningStepMetric,
  type StepModelInfo,
  type StepTelemetryResponse,
  type ToolStepMetric,
} from "../shared/step-telemetry-rpc";

export { parseProviderSubagentAgentId };
import { claudeProjectName } from "./tasks/session-tokens";
import {
  fileStamp,
  loadSqliteModule,
  resolveStepTps,
  withReadOnlySqlite,
  type DatabaseSyncInstance,
} from "./step-telemetry";

export interface ProviderAgentRef {
  provider: string;
  cwd: string;
  createdAt: string;
  sessionId: string | null;
  nativeHandle: string | null;
  subagentId?: string | null;
}

const VALID_SESSION_ID_RE = /^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$/;
const MAX_JSONL_BYTES = 64 * 1024 * 1024;
const MAX_CACHE_ENTRIES = 64;

function nonEmptyString(value: unknown): string | null {
  return typeof value === "string" && value.trim().length > 0 ? value.trim() : null;
}

function formatProviderModel(provider: string | null, model: string | null): string | null {
  if (!model) return null;
  if (!provider || model.includes("/")) return model;
  return `${provider}/${model}`;
}

function isSafeSubagentSegment(name: string): boolean {
  return (
    name.length > 0 &&
    name.length <= 160 &&
    !name.includes("/") &&
    !name.includes("\\") &&
    !name.includes("\0") &&
    !name.includes("..")
  );
}

interface CacheEntry {
  stamp: string;
  response: StepTelemetryResponse;
}

const providerCache = new Map<string, CacheEntry>();

function getCached(cacheKey: string, stamp: string): StepTelemetryResponse | null {
  const entry = providerCache.get(cacheKey);
  return entry && entry.stamp === stamp ? entry.response : null;
}

function setCached(cacheKey: string, stamp: string, response: StepTelemetryResponse): StepTelemetryResponse {
  providerCache.set(cacheKey, { stamp, response });
  while (providerCache.size > MAX_CACHE_ENTRIES) {
    const oldest = providerCache.keys().next().value;
    if (oldest !== undefined) providerCache.delete(oldest);
  }
  return response;
}

function parseTs(value: unknown): number | null {
  if (typeof value === "number" && Number.isFinite(value)) {
    // Distinguish unix epoch seconds (~1e9..1e10) vs milliseconds (~1e12).
    return value >= 1e9 && value < 1e11 ? Math.round(value * 1000) : Math.round(value);
  }
  if (typeof value === "string" && value.trim()) {
    const ms = Date.parse(value.trim());
    return Number.isFinite(ms) ? ms : null;
  }
  return null;
}

function positiveNum(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) && value > 0 ? value : null;
}

function nonNegNum(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) && value >= 0 ? value : null;
}

function extractHintFromArgs(args: unknown): string {
  if (!args) return "";
  if (typeof args === "string") {
    try {
      const parsed = JSON.parse(args) as unknown;
      if (parsed && typeof parsed === "object") return extractHintFromArgs(parsed);
    } catch {
      return args.replace(/\s+/g, " ").trim().slice(0, 140).toLowerCase();
    }
    return "";
  }
  if (typeof args !== "object") return "";
  const rec = args as Record<string, unknown>;
  for (const key of [
    "command",
    "cmd",
    "CommandLine",
    "file_path",
    "filePath",
    "path",
    "Path",
    "pattern",
    "query",
    "url",
    "skill",
    "description",
  ]) {
    const v = rec[key];
    if (typeof v === "string" && v.trim()) {
      return v.replace(/\s+/g, " ").trim().slice(0, 140).toLowerCase();
    }
  }
  return "";
}

function readBoundedFile(path: string): string | null {
  try {
    const st = statSync(path);
    if (!st.isFile() || st.size > MAX_JSONL_BYTES) return null;
    return readFileSync(path, "utf8");
  } catch {
    return null;
  }
}

export function normalizeProviderKind(provider: string | null | undefined): string {
  const norm = String(provider ?? "").trim().toLowerCase();
  if (!norm) return "";
  if (norm === "antigravity" || norm.includes("antigravity")) return "antigravity";
  if (norm === "omp" || norm === "pi" || norm.startsWith("pi-")) return norm === "pi" || norm.startsWith("pi-") ? "pi" : "omp";
  if (norm === "devin" || norm === "devin-acp" || norm.startsWith("devin")) return "devin";
  if (norm === "codex" || norm.startsWith("codex")) return "codex";
  if (norm === "claude" || norm === "claude-code" || norm.startsWith("claude")) return "claude";
  if (norm === "opencode" || norm.startsWith("opencode")) return "opencode";
  return norm;
}

export function isSupportedTelemetryProvider(provider: string | null | undefined): boolean {
  const kind = normalizeProviderKind(provider);
  return (
    kind === "antigravity" ||
    kind === "omp" ||
    kind === "pi" ||
    kind === "devin" ||
    kind === "codex" ||
    kind === "claude" ||
    kind === "opencode"
  );
}

export function extractPersistenceIds(persistence: unknown): {
  sessionId: string | null;
  nativeHandle: string | null;
} {
  if (!persistence) return { sessionId: null, nativeHandle: null };
  if (typeof persistence === "string") {
    const trimmed = persistence.trim();
    if (!trimmed) return { sessionId: null, nativeHandle: null };
    if (trimmed.startsWith("plugin:")) {
      try {
        const parsed = JSON.parse(trimmed.slice(7)) as { data?: { sessionId?: unknown; conversationId?: unknown } };
        const id = parsed?.data?.sessionId ?? parsed?.data?.conversationId;
        return { sessionId: typeof id === "string" && id.trim() ? id.trim() : null, nativeHandle: null };
      } catch {
        return { sessionId: null, nativeHandle: null };
      }
    }
    return { sessionId: trimmed, nativeHandle: null };
  }
  if (typeof persistence !== "object") return { sessionId: null, nativeHandle: null };

  const record = persistence as Record<string, unknown>;
  const meta =
    record.metadata && typeof record.metadata === "object"
      ? (record.metadata as Record<string, unknown>)
      : undefined;

  let nativeHandle =
    typeof record.nativeHandle === "string" && record.nativeHandle.trim() && !record.nativeHandle.startsWith("plugin:")
      ? record.nativeHandle.trim()
      : null;
  if (!nativeHandle && typeof meta?.nativeHandle === "string" && meta.nativeHandle.trim()) {
    nativeHandle = meta.nativeHandle.trim();
  }

  const candidates: unknown[] = [];
  const pushPluginData = (val: unknown) => {
    const data =
      val && typeof val === "object" ? ((val as { data?: Record<string, unknown> }).data ?? null) : null;
    if (data) candidates.push(data.sessionId, data.conversationId);
  };
  pushPluginData(meta?.pluginProviderPersistence);
  for (const raw of [record.sessionId, record.nativeHandle]) {
    if (typeof raw === "string" && raw.startsWith("plugin:")) {
      try {
        pushPluginData(JSON.parse(raw.slice(7)));
      } catch {
        /* ignore */
      }
    }
  }
  candidates.push(
    record.conversationId,
    record.sessionId,
    meta?.conversationId,
    meta?.sessionId,
    nativeHandle,
  );

  let sessionId: string | null = null;
  for (const c of candidates) {
    if (typeof c === "string") {
      const s = c.trim();
      if (s && !s.startsWith("plugin:")) {
        sessionId = s;
        break;
      }
    }
  }
  return { sessionId, nativeHandle };
}

// ==========================================================================
// 1. OMP / Pi (.jsonl session files)
// ==========================================================================

export function parseOmpPiStepTelemetry(jsonlText: string): StepTelemetryResponse {
  const reasoning: ReasoningStepMetric[] = [];
  const tools: ToolStepMetric[] = [];
  const models: StepModelInfo[] = [];
  const pendingTools = new Map<string, { name: string; targetHint: string; startedMs: number }>();

  let stepIdx = 0;
  let prevEventMs: number | null = null;
  let currentModel: string | null = null;
  let currentThinking: string | null = null;

  for (const rawLine of jsonlText.split("\n")) {
    const line = rawLine.trim();
    if (
      !line ||
      (!line.includes('"message"') && !line.includes('"model_change"') && !line.includes('"thinking_level_change"'))
    ) {
      continue;
    }
    let entry: {
      type?: string;
      timestamp?: unknown;
      model?: unknown;
      modelId?: unknown;
      provider?: unknown;
      thinkingLevel?: unknown;
      message?: {
        role?: string;
        provider?: unknown;
        model?: unknown;
        timestamp?: unknown;
        completedAt?: unknown;
        duration?: unknown;
        ttft?: unknown;
        usage?: {
          input?: unknown;
          output?: unknown;
          cacheRead?: unknown;
          cacheWrite?: unknown;
          totalTokens?: unknown;
          reasoningTokens?: unknown;
        };
        toolCallId?: unknown;
        toolName?: unknown;
        content?: unknown;
      };
    };
    try {
      entry = JSON.parse(line);
    } catch {
      continue;
    }
    if (entry.type === "model_change") {
      const next =
        nonEmptyString(entry.model) ??
        formatProviderModel(nonEmptyString(entry.provider), nonEmptyString(entry.modelId));
      if (next) currentModel = next;
      continue;
    }
    if (entry.type === "thinking_level_change") {
      currentThinking = nonEmptyString(entry.thinkingLevel);
      continue;
    }
    if (entry.type !== "message" || !entry.message) continue;
    const msg = entry.message;
    const entryTs = parseTs(entry.timestamp);

    if (msg.role === "user") {
      const ts = parseTs(msg.timestamp) ?? entryTs;
      if (ts != null) prevEventMs = ts;
      continue;
    }

    if (msg.role === "assistant") {
      const startedMs = parseTs(msg.timestamp);
      const completedMs = parseTs(msg.completedAt) ?? entryTs;
      const rawDuration = positiveNum(msg.duration);
      const wallDur =
        rawDuration != null
          ? Math.round(rawDuration)
          : startedMs != null && completedMs != null && completedMs >= startedMs
            ? completedMs - startedMs
            : prevEventMs != null && completedMs != null && completedMs > prevEventMs && completedMs - prevEventMs < 600_000
              ? completedMs - prevEventMs
              : null;
      const ttftMs = positiveNum(msg.ttft) != null ? Math.round(msg.ttft as number) : null;
      const streamingMs =
        wallDur != null && ttftMs != null && wallDur > ttftMs ? Math.max(1, wallDur - ttftMs) : null;
      const outputTokens = nonNegNum(msg.usage?.output) ?? 0;
      const totalTokens =
        nonNegNum(msg.usage?.totalTokens) ??
        (nonNegNum(msg.usage?.input) ?? 0) +
          (nonNegNum(msg.usage?.cacheRead) ?? 0) +
          (nonNegNum(msg.usage?.cacheWrite) ?? 0) +
          outputTokens;
      const speed = resolveStepTps({
        outputTokens,
        ttftMs,
        streamingMs,
        durationMs: wallDur,
      });

      const resolvedDur = speed.durationMs ?? 0;
      const resolvedFinished = completedMs ?? (startedMs != null ? startedMs + resolvedDur : 0);
      const resolvedCreated = startedMs ?? (resolvedFinished > 0 ? resolvedFinished - resolvedDur : 0);

      const resolvedModel =
        formatProviderModel(nonEmptyString(msg.provider), nonEmptyString(msg.model)) ?? currentModel;
      if (resolvedModel) {
        models.push({
          at: resolvedFinished || resolvedCreated,
          model: resolvedModel,
          ...(currentThinking !== null ? { thinkingOptionId: currentThinking } : {}),
        });
      }

      const blocks = Array.isArray(msg.content) ? msg.content : [];
      const thinkingTexts: string[] = [];
      for (const block of blocks) {
        if (!block || typeof block !== "object") continue;
        const b = block as Record<string, unknown>;
        if (b.type === "thinking") {
          const text = typeof b.thinking === "string" ? b.thinking : "";
          if (text.trim()) thinkingTexts.push(text);
        } else if (b.type === "toolCall" || b.type === "tool_use") {
          const callId = typeof b.id === "string" ? b.id.trim() : "";
          const name = typeof b.name === "string" ? b.name : "tool";
          if (callId) {
            pendingTools.set(callId, {
              name,
              targetHint: extractHintFromArgs(b.arguments ?? b.input),
              startedMs: resolvedFinished || resolvedCreated,
            });
          }
        }
      }

      if ((resolvedDur > 0 || speed.tps != null || totalTokens > 0) && (thinkingTexts.length > 0 || outputTokens > 0 || totalTokens > 0)) {
        if (thinkingTexts.length > 0) {
          for (const thought of thinkingTexts) {
            reasoning.push({
              stepIndex: stepIdx++,
              thoughtKey: normalizeThoughtKey(thought),
              createdMs: resolvedCreated,
              finishedMs: resolvedFinished,
              durationMs: resolvedDur,
              ttftMs,
              streamingMs,
              outputTokens,
              ...(totalTokens > 0 ? { totalTokens } : {}),
              tps: speed.tps,
            });
          }
        } else {
          reasoning.push({
            stepIndex: stepIdx++,
            thoughtKey: "",
            createdMs: resolvedCreated,
            finishedMs: resolvedFinished,
            durationMs: resolvedDur,
            ttftMs,
            streamingMs,
            outputTokens,
            ...(totalTokens > 0 ? { totalTokens } : {}),
            tps: speed.tps,
          });
        }
      }

      if (resolvedFinished > 0) prevEventMs = resolvedFinished;
      continue;
    }

    if (msg.role === "toolResult" || msg.role === "tool") {
      const callId = typeof msg.toolCallId === "string" ? msg.toolCallId.trim() : "";
      const completedMs = parseTs(msg.timestamp) ?? entryTs;
      if (completedMs == null) continue;
      const pending = callId ? pendingTools.get(callId) : undefined;
      if (callId) pendingTools.delete(callId);
      const startedMs = pending?.startedMs ?? prevEventMs ?? completedMs;
      const durationMs = Math.max(0, completedMs - startedMs);
      const name = (typeof msg.toolName === "string" && msg.toolName) || pending?.name || "tool";
      tools.push({
        stepIndex: stepIdx++,
        ...(callId ? { callId } : {}),
        name,
        family: normalizeToolFamily(name),
        targetHint: pending?.targetHint ?? "",
        startedMs,
        completedMs,
        durationMs,
      });
      prevEventMs = completedMs;
    }
  }

  return { available: true, reasoning, tools, ...(models.length > 0 ? { models } : {}) };
}

function pathWithinRoots(filePath: string, roots: readonly string[]): boolean {
  if (!isAbsolute(filePath) || filePath.includes("..")) return false;
  const normalized = resolve(filePath);
  return roots.some((r) => normalized.startsWith(r.endsWith("/") ? r : `${r}/`));
}

function readOmpParentSessionPath(jsonlPath: string, roots: readonly string[]): string | null {
  try {
    const raw = readFileSync(jsonlPath, "utf8").slice(0, 8192);
    for (const line of raw.split("\n")) {
      const trimmed = line.trim();
      if (!trimmed || !trimmed.includes('"parentSession"')) continue;
      const parsed = JSON.parse(trimmed) as { type?: unknown; parentSession?: unknown };
      if (parsed.type === "session" && typeof parsed.parentSession === "string") {
        const candidate = parsed.parentSession.trim();
        if (candidate.endsWith(".jsonl") && pathWithinRoots(candidate, roots) && existsSync(candidate)) {
          return candidate;
        }
      }
    }
  } catch {
    /* ignore */
  }
  return null;
}

function searchOmpSubagentInDir(sessionDir: string, subagentId: string, depth: number): string | null {
  const targetFile = `${subagentId}.jsonl`;
  const direct = join(sessionDir, targetFile);
  if (existsSync(direct)) return direct;

  if (depth <= 0) return null;

  // Nested subagents may be stored as `<sessionDir>/<ParentSub>/<ParentSub>.<ChildSub>.jsonl`.
  const dotIdx = subagentId.indexOf(".");
  if (dotIdx > 0) {
    const parentSub = subagentId.slice(0, dotIdx);
    if (isSafeSubagentSegment(parentSub)) {
      const nested = join(sessionDir, parentSub, targetFile);
      if (existsSync(nested)) return nested;
    }
  }

  try {
    const suffix = `.${targetFile}`;
    for (const entry of readdirSync(sessionDir, { withFileTypes: true })) {
      if (!entry.isDirectory()) continue;
      if (entry.name === "blobs" || entry.name === "local" || entry.name === "url-search") continue;
      const subDir = join(sessionDir, entry.name);
      const exact = join(subDir, targetFile);
      if (existsSync(exact)) return exact;
      for (const child of readdirSync(subDir)) {
        if (child.endsWith(suffix)) return join(subDir, child);
      }
      if (depth > 1) {
        const deeper = searchOmpSubagentInDir(subDir, subagentId, depth - 1);
        if (deeper) return deeper;
      }
    }
  } catch {
    /* ignore */
  }
  return null;
}

export function locateOmpPiSubagentFile(
  parentSessionPath: string,
  subagentId: string,
  roots: readonly string[],
): string | null {
  if (!parentSessionPath.endsWith(".jsonl") || !isSafeSubagentSegment(subagentId)) return null;
  const visited = new Set<string>();
  let current: string | null = parentSessionPath;
  for (let hop = 0; hop < 4 && current; hop++) {
    if (visited.has(current)) break;
    visited.add(current);
    const sessionDir = current.slice(0, -".jsonl".length);
    if (existsSync(sessionDir)) {
      const hit = searchOmpSubagentInDir(sessionDir, subagentId, 2);
      if (hit) return hit;
    }
    current = readOmpParentSessionPath(current, roots);
  }
  return null;
}

function locateOmpPiSessionById(sessionId: string, roots: readonly string[]): string | null {
  if (!VALID_SESSION_ID_RE.test(sessionId)) return null;
  const suffix = `_${sessionId}.jsonl`;
  for (const root of roots) {
    const sessionsDir = join(root, "agent", "sessions");
    try {
      if (!existsSync(sessionsDir)) continue;
      for (const proj of readdirSync(sessionsDir, { withFileTypes: true })) {
        if (!proj.isDirectory()) continue;
        const projDir = join(sessionsDir, proj.name);
        for (const f of readdirSync(projDir)) {
          if (f.endsWith(suffix) || f === `${sessionId}.jsonl`) {
            return join(projDir, f);
          }
        }
      }
    } catch {
      /* ignore */
    }
  }
  return null;
}

function locateOmpPiFile(agent: ProviderAgentRef): string | null {
  const home = homedir();
  const ompRoot = resolve(process.env.OMP_HOME?.trim() || join(home, ".omp"));
  const piRoot = resolve(process.env.PI_HOME?.trim() || join(home, ".pi"));
  const roots = [ompRoot, piRoot];

  let parentPath: string | null = null;
  if (
    agent.nativeHandle &&
    agent.nativeHandle.endsWith(".jsonl") &&
    pathWithinRoots(agent.nativeHandle, roots) &&
    existsSync(agent.nativeHandle)
  ) {
    parentPath = agent.nativeHandle;
  } else if (agent.sessionId) {
    parentPath = locateOmpPiSessionById(agent.sessionId, roots);
  }

  if (agent.subagentId) {
    if (parentPath) {
      const subPath = locateOmpPiSubagentFile(parentPath, agent.subagentId, roots);
      if (subPath) return subPath;
    }
    return locateOmpPiSessionById(agent.subagentId, roots);
  }

  return parentPath;
}

export function readOmpPiStepTelemetry(agent: ProviderAgentRef): StepTelemetryResponse {
  const path = locateOmpPiFile(agent);
  if (!path) return { available: true, reasoning: [], tools: [] };
  const stamp = `${path}|${fileStamp(path)}`;
  const cacheKey = `omppi:${path}`;
  const cached = getCached(cacheKey, stamp);
  if (cached) return cached;
  const text = readBoundedFile(path);
  if (!text) return { available: true, reasoning: [], tools: [] };
  return setCached(cacheKey, stamp, parseOmpPiStepTelemetry(text));
}

// ==========================================================================
// 2. Devin / devin-acp (sessions.db: message_nodes + live_row_times)
// ==========================================================================

export interface DevinNodeRow {
  node_id: number;
  created_at: number | string | null;
  chat_message: string;
}

export interface DevinLiveRowTime {
  row_key: string;
  started_at: string;
}

export function parseDevinStepTelemetry(
  nodes: readonly DevinNodeRow[],
  liveTimes: readonly DevinLiveRowTime[],
): StepTelemetryResponse {
  const liveMap = new Map<string, number>();
  for (const row of liveTimes) {
    const ts = parseTs(row.started_at);
    if (ts != null) liveMap.set(row.row_key, ts);
  }

  interface AssistantEntry {
    order: number;
    messageId: string;
    thoughtKey: string;
    createdMs: number;
    finishedMs: number;
    durationMs: number;
    ttftMs: number | null;
    streamingMs: number | null;
    outputTokens: number;
    totalTokens: number;
    tps: number | null;
    model: string | null;
    thinkingOptionId: string | null;
  }

  const assistantByMsgId = new Map<string, AssistantEntry>();
  const toolByCallId = new Map<string, ToolStepMetric>();
  let order = 0;

  for (const row of nodes) {
    let cm: {
      message_id?: string;
      role?: string;
      name?: string;
      model?: unknown;
      tool_call_id?: string;
      thinking?: string | { thinking?: string } | null;
      reasoning_content?: string | null;
      metadata?: {
        model?: unknown;
        model_name?: unknown;
        num_tokens?: number | null;
        created_at?: string | null;
        started_generation_at?: string | null;
        telemetry?: { operation?: string };
        metrics?: {
          ttft_ms?: number | null;
          total_time_ms?: number | null;
          input_tokens?: number | null;
          output_tokens?: number | null;
          cache_read_tokens?: number | null;
          cache_creation_tokens?: number | null;
          context_input_tokens?: number | null;
          tokens_per_sec?: number | null;
        } | null;
        extensions?: Record<string, unknown>;
      } | null;
    };
    try {
      cm = JSON.parse(row.chat_message);
    } catch {
      continue;
    }

    if (cm.role === "assistant") {
      const msgId = typeof cm.message_id === "string" && cm.message_id ? cm.message_id : `node:${row.node_id}`;
      const rawThinking =
        typeof cm.thinking === "string"
          ? cm.thinking
          : cm.thinking && typeof cm.thinking === "object" && typeof cm.thinking.thinking === "string"
            ? cm.thinking.thinking
            : typeof cm.reasoning_content === "string"
              ? cm.reasoning_content
              : "";
      const thoughtKey = normalizeThoughtKey(rawThinking);

      const meta = cm.metadata;
      const metrics = meta?.metrics;
      const finishedMs = parseTs(meta?.created_at) ?? parseTs(row.created_at) ?? 0;
      const liveStartMs = liveMap.get(`thought:${msgId}`) ?? null;
      const startedMs = parseTs(meta?.started_generation_at) ?? liveStartMs;

      const totalTimeMs = positiveNum(metrics?.total_time_ms);
      const wallDur =
        totalTimeMs != null
          ? Math.round(totalTimeMs)
          : startedMs != null && finishedMs > startedMs
            ? finishedMs - startedMs
            : null;
      const ttftMs = positiveNum(metrics?.ttft_ms) != null ? Math.round(metrics!.ttft_ms!) : null;
      const streamingMs =
        wallDur != null && ttftMs != null && wallDur > ttftMs ? Math.max(1, wallDur - ttftMs) : null;
      const outputTokens = nonNegNum(metrics?.output_tokens) ?? nonNegNum(meta?.num_tokens) ?? 0;
      const contextIn =
        nonNegNum(metrics?.context_input_tokens) ??
        (nonNegNum(metrics?.input_tokens) ?? 0) +
          (nonNegNum(metrics?.cache_read_tokens) ?? 0) +
          (nonNegNum(metrics?.cache_creation_tokens) ?? 0);
      const totalTokens = contextIn + outputTokens;

      const directTps = positiveNum(metrics?.tokens_per_sec);
      const computed = resolveStepTps({
        outputTokens,
        ttftMs,
        streamingMs,
        durationMs: wallDur,
      });
      const tps = directTps ?? computed.tps;
      const durationMs = computed.durationMs ?? wallDur ?? 0;
      const ext = meta?.extensions;
      const model =
        nonEmptyString(cm.model) ??
        nonEmptyString(meta?.model) ??
        nonEmptyString(meta?.model_name) ??
        nonEmptyString(ext?.model) ??
        nonEmptyString(ext?.model_name);
      const thinkingOptionId =
        nonEmptyString(ext?.reasoning_effort) ?? nonEmptyString(ext?.thinking_level);

      if (durationMs <= 0 && tps == null && totalTokens <= 0 && !model) continue;
      const resolvedCreated = startedMs ?? (finishedMs > 0 ? finishedMs - durationMs : 0);
      const resolvedFinished = finishedMs > 0 ? finishedMs : resolvedCreated + durationMs;

      const existing = assistantByMsgId.get(msgId);
      // Devin may emit multiple snapshots per message_id; keep the richer thought/metrics copy.
      if (
        !existing ||
        (!existing.thoughtKey && thoughtKey) ||
        (!existing.model && model) ||
        (existing.tps == null && tps != null) ||
        totalTokens > existing.totalTokens ||
        durationMs > existing.durationMs
      ) {
        assistantByMsgId.set(msgId, {
          order: existing?.order ?? order++,
          messageId: msgId,
          thoughtKey: thoughtKey || existing?.thoughtKey || "",
          createdMs: resolvedCreated || existing?.createdMs || 0,
          finishedMs: resolvedFinished || existing?.finishedMs || 0,
          durationMs: Math.max(durationMs, existing?.durationMs ?? 0),
          ttftMs: ttftMs ?? existing?.ttftMs ?? null,
          streamingMs: streamingMs ?? existing?.streamingMs ?? null,
          outputTokens: Math.max(outputTokens, existing?.outputTokens ?? 0),
          totalTokens: Math.max(totalTokens, existing?.totalTokens ?? 0),
          tps: tps ?? existing?.tps ?? null,
          model: model ?? existing?.model ?? null,
          thinkingOptionId: thinkingOptionId ?? existing?.thinkingOptionId ?? null,
        });
      }
      continue;
    }

    if (cm.role === "tool") {
      const callId = typeof cm.tool_call_id === "string" ? cm.tool_call_id.trim() : "";
      if (!callId) continue;
      const ext = cm.metadata?.extensions;
      const timing =
        ext && typeof ext["chisel/tool_call_timing"] === "object" && ext["chisel/tool_call_timing"] !== null
          ? (ext["chisel/tool_call_timing"] as {
              started_at?: unknown;
              finished_at?: unknown;
              duration_ms?: unknown;
            })
          : null;

      const timingStart = parseTs(timing?.started_at);
      const timingEnd = parseTs(timing?.finished_at);
      const liveStart = liveMap.get(`tool:${callId}`) ?? null;
      const fallbackEnd = parseTs(cm.metadata?.created_at) ?? parseTs(row.created_at) ?? 0;

      const startedMs = timingStart ?? liveStart ?? fallbackEnd;
      const completedMs = timingEnd ?? fallbackEnd;
      const explicitDur = nonNegNum(timing?.duration_ms);
      const durationMs =
        explicitDur != null
          ? Math.round(explicitDur)
          : completedMs >= startedMs
            ? completedMs - startedMs
            : 0;

      const name =
        (typeof cm.name === "string" && cm.name) ||
        (typeof cm.metadata?.telemetry?.operation === "string" && cm.metadata.telemetry.operation) ||
        "tool";

      toolByCallId.set(callId, {
        stepIndex: order++,
        callId,
        name,
        family: normalizeToolFamily(name),
        targetHint: "",
        startedMs,
        completedMs,
        durationMs,
      });
    }
  }

  const sortedAssistants = [...assistantByMsgId.values()].sort((a, b) => a.order - b.order);
  const models: StepModelInfo[] = [];
  const reasoning: ReasoningStepMetric[] = [];
  for (const entry of sortedAssistants) {
    if (entry.model) {
      models.push({
        at: entry.finishedMs || entry.createdMs,
        model: entry.model,
        ...(entry.thinkingOptionId ? { thinkingOptionId: entry.thinkingOptionId } : {}),
      });
    }
    if (entry.durationMs <= 0 && entry.tps == null && entry.totalTokens <= 0) continue;
    reasoning.push({
      stepIndex: reasoning.length,
      thoughtKey: entry.thoughtKey,
      createdMs: entry.createdMs,
      finishedMs: entry.finishedMs,
      durationMs: entry.durationMs,
      ttftMs: entry.ttftMs,
      streamingMs: entry.streamingMs,
      outputTokens: entry.outputTokens,
      ...(entry.totalTokens > 0 ? { totalTokens: entry.totalTokens } : {}),
      tps: entry.tps,
    });
  }

  const tools = [...toolByCallId.values()].sort((a, b) => a.stepIndex - b.stepIndex);
  return { available: true, reasoning, tools, ...(models.length > 0 ? { models } : {}) };
}

function candidateDevinDbPaths(): string[] {
  const home = homedir();
  const paths: string[] = [];
  const push = (p: string | undefined) => {
    if (!p) return;
    const resolved = resolve(p);
    if (!paths.includes(resolved)) paths.push(resolved);
  };
  if (process.env.DEVIN_CLI_DATA_DIR?.trim()) {
    push(join(process.env.DEVIN_CLI_DATA_DIR.trim(), "sessions.db"));
  }
  if (process.env.XDG_DATA_HOME?.trim()) {
    push(join(process.env.XDG_DATA_HOME.trim(), "devin", "cli", "sessions.db"));
  }
  push(join(home, ".local", "share", "devin", "cli", "sessions.db"));
  push(join(home, "Library", "Application Support", "devin", "cli", "sessions.db"));
  return paths;
}

export function readDevinStepTelemetry(sessionId: string): StepTelemetryResponse {
  if (!VALID_SESSION_ID_RE.test(sessionId)) return { available: true, reasoning: [], tools: [] };
  const dbPath = candidateDevinDbPaths().find((p) => existsSync(p));
  if (!dbPath) return { available: true, reasoning: [], tools: [] };

  const stamp = [dbPath, fileStamp(dbPath), fileStamp(`${dbPath}-wal`)].join("|");
  const cacheKey = `devin:${sessionId}`;
  const cached = getCached(cacheKey, stamp);
  if (cached) return cached;

  const sqlite = loadSqliteModule();
  if (!sqlite) return { available: true, reasoning: [], tools: [] };

  const raw = withReadOnlySqlite(sqlite, dbPath, (db: DatabaseSyncInstance) => {
    const nodes = db
      .prepare(
        "SELECT node_id, created_at, chat_message FROM message_nodes WHERE session_id = ? AND (chat_message LIKE '%\"role\":\"assistant\"%' OR chat_message LIKE '%\"role\":\"tool\"%') ORDER BY node_id ASC",
      )
      .all(sessionId) as unknown as DevinNodeRow[];
    let liveTimes: DevinLiveRowTime[] = [];
    try {
      liveTimes = db
        .prepare("SELECT row_key, started_at FROM live_row_times WHERE session_id = ?")
        .all(sessionId) as unknown as DevinLiveRowTime[];
    } catch {
      /* live_row_times optional on older schemas */
    }
    return { nodes, liveTimes };
  });

  if (!raw) return { available: true, reasoning: [], tools: [] };
  return setCached(cacheKey, stamp, parseDevinStepTelemetry(raw.nodes, raw.liveTimes));
}

// ==========================================================================
// 3. Codex (thread_history_1.sqlite + optional rollout .jsonl)
// ==========================================================================

export interface CodexThreadItemRow {
  item_id: string;
  item_type: string;
  created_at_ms: number | null;
  started_at_ms: number | null;
  completed_at_ms: number | null;
  item_json: string;
}

interface CodexTokenSample {
  atMs: number;
  outputTokens: number;
  totalTokens: number;
}

function codexItemFamily(itemType: string): string {
  switch (itemType) {
    case "commandExecution":
      return "shell";
    case "fileChange":
      return "edit";
    case "mcpToolCall":
      return "mcp";
    case "webSearch":
      return "search";
    case "collabAgentToolCall":
    case "subAgentActivity":
      return "agent";
    case "imageView":
      return "read";
    default:
      return normalizeToolFamily(itemType);
  }
}

export function parseCodexRolloutTelemetry(jsonlText: string): {
  tokens: CodexTokenSample[];
  models: StepModelInfo[];
  fallback: StepTelemetryResponse;
} {
  const tokens: CodexTokenSample[] = [];
  const models: StepModelInfo[] = [];
  const reasoning: ReasoningStepMetric[] = [];
  const tools: ToolStepMetric[] = [];
  const pendingCalls = new Map<string, { name: string; targetHint: string; startedMs: number }>();

  let stepIdx = 0;
  let prevTs: number | null = null;
  let currentModel: string | null = null;
  let currentEffort: string | null = null;

  for (const rawLine of jsonlText.split("\n")) {
    const line = rawLine.trim();
    if (!line) continue;
    let entry: {
      type?: string;
      timestamp?: unknown;
      payload?: Record<string, unknown>;
    };
    try {
      entry = JSON.parse(line);
    } catch {
      continue;
    }
    const ts = parseTs(entry.timestamp);
    const payload = entry.payload;
    if (!payload) continue;
    const pType = typeof payload.type === "string" ? payload.type : "";

    if (entry.type === "turn_context") {
      const nextModel = nonEmptyString(payload.model);
      if (nextModel) currentModel = nextModel;
      const nextEffort = nonEmptyString(payload.effort);
      if (nextEffort) currentEffort = nextEffort;
      else if (payload.effort === null) currentEffort = null;
      continue;
    }

    if (entry.type === "event_msg" && pType === "task_complete" && ts != null) {
      if (currentModel) {
        models.push({
          at: ts,
          model: currentModel,
          ...(currentEffort !== null ? { thinkingOptionId: currentEffort } : {}),
        });
      }
      continue;
    }

    if (entry.type === "event_msg" && pType === "token_count" && ts != null) {
      const info = payload.info as
        | {
            last_token_usage?: {
              input_tokens?: unknown;
              output_tokens?: unknown;
              total_tokens?: unknown;
              reasoning_output_tokens?: unknown;
            };
          }
        | null
        | undefined;
      const out = nonNegNum(info?.last_token_usage?.output_tokens) ?? 0;
      const total =
        nonNegNum(info?.last_token_usage?.total_tokens) ??
        (nonNegNum(info?.last_token_usage?.input_tokens) ?? 0) + out;
      if (out > 0 || total > 0) tokens.push({ atMs: ts, outputTokens: out, totalTokens: total });
      continue;
    }

    if (entry.type === "response_item" && ts != null) {
      if (pType === "reasoning") {
        if (currentModel) {
          models.push({
            at: ts,
            model: currentModel,
            ...(currentEffort !== null ? { thinkingOptionId: currentEffort } : {}),
          });
        }
        const summaryParts: string[] = [];
        if (Array.isArray(payload.summary)) {
          for (const s of payload.summary) {
            if (typeof s === "string") summaryParts.push(s);
            else if (s && typeof s === "object" && typeof (s as { text?: unknown }).text === "string") {
              summaryParts.push((s as { text: string }).text);
            }
          }
        }
        const thoughtKey = normalizeThoughtKey(summaryParts.join("\n"));
        const durationMs =
          prevTs != null && ts > prevTs && ts - prevTs < 600_000 ? ts - prevTs : 0;
        if (durationMs > 0) {
          reasoning.push({
            stepIndex: stepIdx++,
            thoughtKey,
            createdMs: ts - durationMs,
            finishedMs: ts,
            durationMs,
            ttftMs: null,
            streamingMs: null,
            outputTokens: 0,
            tps: null,
          });
        }
        prevTs = ts;
      } else if (pType === "function_call" || pType === "custom_tool_call") {
        const callId = typeof payload.call_id === "string" ? payload.call_id.trim() : "";
        const name = typeof payload.name === "string" ? payload.name : "tool";
        if (callId) {
          pendingCalls.set(callId, {
            name,
            targetHint: extractHintFromArgs(payload.arguments ?? payload.input),
            startedMs: ts,
          });
        }
        prevTs = ts;
      } else if (pType === "function_call_output" || pType === "custom_tool_call_output") {
        const callId = typeof payload.call_id === "string" ? payload.call_id.trim() : "";
        const pending = callId ? pendingCalls.get(callId) : undefined;
        if (callId) pendingCalls.delete(callId);
        const startedMs = pending?.startedMs ?? prevTs ?? ts;
        const durationMs = Math.max(0, ts - startedMs);
        const name = pending?.name ?? "tool";
        tools.push({
          stepIndex: stepIdx++,
          ...(callId ? { callId } : {}),
          name,
          family: normalizeToolFamily(name),
          targetHint: pending?.targetHint ?? "",
          startedMs,
          completedMs: ts,
          durationMs,
        });
        prevTs = ts;
      } else if (pType === "message") {
        if (payload.role === "assistant" && currentModel) {
          models.push({
            at: ts,
            model: currentModel,
            ...(currentEffort !== null ? { thinkingOptionId: currentEffort } : {}),
          });
        }
        prevTs = ts;
      }
    }
  }

  // Enrich fallback reasoning items with nearby token_count output tokens.
  attachCodexTokens(reasoning, tokens);
  return { tokens, models, fallback: { available: true, reasoning, tools, ...(models.length > 0 ? { models } : {}) } };
}

function attachCodexTokens(reasoning: ReasoningStepMetric[], tokens: readonly CodexTokenSample[]): void {
  if (tokens.length === 0 || reasoning.length === 0) return;
  let cursor = 0;
  for (const item of reasoning) {
    if (item.outputTokens > 0 || item.durationMs <= 0) continue;
    while (cursor < tokens.length && tokens[cursor]!.atMs < item.createdMs - 2_000) {
      cursor++;
    }
    const candidate = tokens[cursor];
    if (candidate && candidate.atMs <= item.finishedMs + 10_000) {
      item.outputTokens = candidate.outputTokens;
      if (candidate.totalTokens > 0) item.totalTokens = candidate.totalTokens;
      const speed = resolveStepTps({
        outputTokens: candidate.outputTokens,
        durationMs: item.durationMs,
      });
      item.tps = speed.tps;
      cursor++;
    }
  }
}

export function parseCodexThreadItems(
  rows: readonly CodexThreadItemRow[],
  tokens: readonly CodexTokenSample[] = [],
): StepTelemetryResponse {
  const reasoning: ReasoningStepMetric[] = [];
  const tools: ToolStepMetric[] = [];
  let stepIdx = 0;

  for (const row of rows) {
    const startedMs = parseTs(row.started_at_ms) ?? parseTs(row.created_at_ms);
    const completedMs = parseTs(row.completed_at_ms) ?? startedMs;
    if (startedMs == null || completedMs == null) continue;
    const durationMs = Math.max(0, completedMs - startedMs);

    let parsed: Record<string, unknown> | null = null;
    try {
      parsed = JSON.parse(row.item_json) as Record<string, unknown>;
    } catch {
      parsed = null;
    }

    if (row.item_type === "reasoning") {
      if (durationMs <= 0) continue;
      const parts: string[] = [];
      for (const field of [parsed?.summary, parsed?.content]) {
        if (Array.isArray(field)) {
          for (const el of field) {
            if (typeof el === "string" && el.trim()) parts.push(el);
            else if (el && typeof el === "object" && typeof (el as { text?: unknown }).text === "string") {
              parts.push((el as { text: string }).text);
            }
          }
        }
      }
      reasoning.push({
        stepIndex: stepIdx++,
        thoughtKey: normalizeThoughtKey(parts.join("\n")),
        createdMs: startedMs,
        finishedMs: completedMs,
        durationMs,
        ttftMs: null,
        streamingMs: null,
        outputTokens: 0,
        tps: null,
      });
      continue;
    }

    if (
      row.item_type === "commandExecution" ||
      row.item_type === "fileChange" ||
      row.item_type === "mcpToolCall" ||
      row.item_type === "webSearch" ||
      row.item_type === "collabAgentToolCall" ||
      row.item_type === "imageView" ||
      row.item_type === "imageGeneration"
    ) {
      const name =
        (typeof parsed?.tool === "string" && parsed.tool) ||
        row.item_type;
      const targetHint =
        typeof parsed?.command === "string"
          ? parsed.command.replace(/\s+/g, " ").trim().slice(0, 140).toLowerCase()
          : extractHintFromArgs(parsed?.arguments ?? parsed);
      tools.push({
        stepIndex: stepIdx++,
        callId: row.item_id,
        name,
        family: codexItemFamily(row.item_type),
        targetHint,
        startedMs,
        completedMs,
        durationMs,
      });
    }
  }

  attachCodexTokens(reasoning, tokens);
  return { available: true, reasoning, tools };
}

function locateCodexRolloutSync(codexDir: string, createdAt: string, sessionId: string): string | null {
  if (!VALID_SESSION_ID_RE.test(sessionId)) return null;
  const suffix = `-${sessionId}.jsonl`;

  // 1. Fast lookup from state_5.sqlite when present.
  const stateDb = join(codexDir, "state_5.sqlite");
  if (existsSync(stateDb)) {
    const sqlite = loadSqliteModule();
    if (sqlite) {
      const rolloutPath = withReadOnlySqlite(sqlite, stateDb, (db) => {
        const row = db
          .prepare("SELECT rollout_path FROM threads WHERE id = ? LIMIT 1")
          .get(sessionId) as { rollout_path?: unknown } | undefined;
        return typeof row?.rollout_path === "string" ? row.rollout_path : null;
      });
      if (rolloutPath && existsSync(rolloutPath)) return rolloutPath;
    }
  }

  // 2. Date-bucket scan under sessions/ and archived_sessions/.
  const pick = (dir: string): string | null => {
    try {
      if (!existsSync(dir)) return null;
      const hit = readdirSync(dir).find((name) => name.endsWith(suffix));
      return hit ? join(dir, hit) : null;
    } catch {
      return null;
    }
  };

  const sessionsDir = join(codexDir, "sessions");
  const created = Date.parse(createdAt);
  if (Number.isFinite(created)) {
    for (const shift of [0, -1, 1]) {
      const d = new Date(created + shift * 86_400_000);
      const bucket = join(
        sessionsDir,
        String(d.getFullYear()),
        String(d.getMonth() + 1).padStart(2, "0"),
        String(d.getDate()).padStart(2, "0"),
      );
      const hit = pick(bucket);
      if (hit) return hit;
    }
  }
  return pick(join(codexDir, "archived_sessions"));
}

export function readCodexStepTelemetry(agent: ProviderAgentRef): StepTelemetryResponse {
  const sessionId = agent.subagentId ?? agent.sessionId;
  if (!sessionId || !VALID_SESSION_ID_RE.test(sessionId)) {
    return { available: true, reasoning: [], tools: [] };
  }
  const codexDir = resolve(process.env.CODEX_HOME?.trim() || join(homedir(), ".codex"));
  const historyDb = join(codexDir, "thread_history_1.sqlite");
  const hasHistoryDb = existsSync(historyDb);
  const rolloutPath = locateCodexRolloutSync(codexDir, agent.createdAt, sessionId);

  if (!hasHistoryDb && !rolloutPath) {
    return { available: true, reasoning: [], tools: [] };
  }

  const stamp = [
    hasHistoryDb ? historyDb : "",
    hasHistoryDb ? fileStamp(historyDb) : "",
    hasHistoryDb ? fileStamp(`${historyDb}-wal`) : "",
    rolloutPath ?? "",
    fileStamp(rolloutPath),
  ].join("|");
  const cacheKey = `codex:${sessionId}`;
  const cached = getCached(cacheKey, stamp);
  if (cached) return cached;

  let rolloutParsed: { tokens: CodexTokenSample[]; models: StepModelInfo[]; fallback: StepTelemetryResponse } | null = null;
  if (rolloutPath) {
    const text = readBoundedFile(rolloutPath);
    if (text) rolloutParsed = parseCodexRolloutTelemetry(text);
  }

  if (hasHistoryDb) {
    const sqlite = loadSqliteModule();
    if (sqlite) {
      const rows = withReadOnlySqlite(sqlite, historyDb, (db) =>
        db
          .prepare(
            "SELECT item_id, item_type, created_at_ms, started_at_ms, completed_at_ms, item_json FROM thread_items WHERE thread_id = ? ORDER BY rollout_ordinal ASC",
          )
          .all(sessionId) as unknown as CodexThreadItemRow[],
      );
      if (rows && rows.length > 0) {
        const parsed = parseCodexThreadItems(rows, rolloutParsed?.tokens ?? []);
        return setCached(
          cacheKey,
          stamp,
          rolloutParsed?.models.length ? { ...parsed, models: rolloutParsed.models } : parsed,
        );
      }
    }
  }

  if (rolloutParsed) {
    return setCached(cacheKey, stamp, rolloutParsed.fallback);
  }
  return { available: true, reasoning: [], tools: [] };
}

// ==========================================================================
// 4. Claude Code (<CLAUDE_CONFIG_DIR>/projects/<cwd>/<session>.jsonl)
// ==========================================================================

export function parseClaudeStepTelemetry(jsonlText: string): StepTelemetryResponse {
  interface ClaudeAssistantGroup {
    order: number;
    prevEventMs: number | null;
    firstLineMs: number;
    lastLineMs: number;
    thinkingTexts: string[];
    outputTokens: number;
    totalTokens: number;
    model: string | null;
    effort: string | null;
  }

  const assistantGroups = new Map<string, ClaudeAssistantGroup>();
  const toolStarts = new Map<string, { name: string; targetHint: string; startedMs: number }>();
  const tools: ToolStepMetric[] = [];

  let order = 0;
  let prevBoundaryMs: number | null = null;

  for (const rawLine of jsonlText.split("\n")) {
    const line = rawLine.trim();
    if (!line) continue;
    let entry: {
      type?: string;
      timestamp?: unknown;
      effort?: unknown;
      toolUseResult?: { durationMs?: unknown } | null;
      message?: {
        id?: string;
        role?: string;
        model?: string;
        usage?: {
          input_tokens?: unknown;
          output_tokens?: unknown;
          cache_creation_input_tokens?: unknown;
          cache_read_input_tokens?: unknown;
        };
        content?: unknown;
      };
    };
    try {
      entry = JSON.parse(line);
    } catch {
      continue;
    }

    const ts = parseTs(entry.timestamp);
    if (ts == null) continue;

    if (entry.type === "assistant" && entry.message) {
      if (entry.message.model === "<synthetic>") continue;
      const msgId = typeof entry.message.id === "string" && entry.message.id ? entry.message.id : `line:${order}`;
      const entryModel = nonEmptyString(entry.message.model);
      const entryEffort = nonEmptyString(entry.effort);
      let group = assistantGroups.get(msgId);
      if (!group) {
        group = {
          order: order++,
          prevEventMs: prevBoundaryMs,
          firstLineMs: ts,
          lastLineMs: ts,
          thinkingTexts: [],
          outputTokens: 0,
          totalTokens: 0,
          model: entryModel,
          effort: entryEffort,
        };
        assistantGroups.set(msgId, group);
      } else {
        if (ts < group.firstLineMs) group.firstLineMs = ts;
        if (ts > group.lastLineMs) group.lastLineMs = ts;
        if (entryModel) group.model = entryModel;
        if (entryEffort) group.effort = entryEffort;
      }

      const usage = entry.message.usage;
      const out = nonNegNum(usage?.output_tokens);
      if (out != null && out > group.outputTokens) group.outputTokens = out;
      if (usage) {
        const total =
          (nonNegNum(usage.input_tokens) ?? 0) +
          (nonNegNum(usage.cache_creation_input_tokens) ?? 0) +
          (nonNegNum(usage.cache_read_input_tokens) ?? 0) +
          (out ?? 0);
        if (total > group.totalTokens) group.totalTokens = total;
      }

      const blocks = Array.isArray(entry.message.content) ? entry.message.content : [];
      for (const block of blocks) {
        if (!block || typeof block !== "object") continue;
        const b = block as Record<string, unknown>;
        if (b.type === "thinking" && typeof b.thinking === "string" && b.thinking.trim()) {
          if (!group.thinkingTexts.includes(b.thinking)) group.thinkingTexts.push(b.thinking);
        } else if (b.type === "tool_use" && typeof b.id === "string" && b.id.trim()) {
          const name = typeof b.name === "string" ? b.name : "tool";
          toolStarts.set(b.id.trim(), {
            name,
            targetHint: extractHintFromArgs(b.input),
            startedMs: ts,
          });
        }
      }
      continue;
    }

    if (entry.type === "user" && entry.message) {
      const blocks = Array.isArray(entry.message.content) ? entry.message.content : [];
      let hadToolResult = false;
      const explicitToolDur = nonNegNum(entry.toolUseResult?.durationMs);
      for (const block of blocks) {
        if (!block || typeof block !== "object") continue;
        const b = block as Record<string, unknown>;
        if (b.type === "tool_result" && typeof b.tool_use_id === "string" && b.tool_use_id.trim()) {
          hadToolResult = true;
          const callId = b.tool_use_id.trim();
          const pending = toolStarts.get(callId);
          toolStarts.delete(callId);
          const startedMs = pending?.startedMs ?? ts;
          const durationMs =
            explicitToolDur != null
              ? Math.round(explicitToolDur)
              : Math.max(0, ts - startedMs);
          const name = pending?.name ?? "tool";
          tools.push({
            stepIndex: order++,
            callId,
            name,
            family: normalizeToolFamily(name),
            targetHint: pending?.targetHint ?? "",
            startedMs,
            completedMs: ts,
            durationMs,
          });
        }
      }
      if (hadToolResult || blocks.length > 0 || typeof entry.message.content === "string") {
        prevBoundaryMs = ts;
      }
    }
  }

  const reasoning: ReasoningStepMetric[] = [];
  const models: StepModelInfo[] = [];
  for (const group of [...assistantGroups.values()].sort((a, b) => a.order - b.order)) {
    if (group.model) {
      models.push({
        at: group.lastLineMs,
        model: group.model,
        ...(group.effort ? { thinkingOptionId: group.effort } : {}),
      });
    }
    const spanMs = group.lastLineMs > group.firstLineMs ? group.lastLineMs - group.firstLineMs : null;
    const fromBoundaryMs =
      group.prevEventMs != null &&
      group.lastLineMs > group.prevEventMs &&
      group.lastLineMs - group.prevEventMs < 600_000
        ? group.lastLineMs - group.prevEventMs
        : null;
    const wallDur = fromBoundaryMs ?? spanMs;
    const ttftMs =
      group.prevEventMs != null &&
      group.firstLineMs > group.prevEventMs &&
      group.firstLineMs - group.prevEventMs < 600_000
        ? group.firstLineMs - group.prevEventMs
        : null;

    const speed = resolveStepTps({
      outputTokens: group.outputTokens,
      ttftMs,
      streamingMs: spanMs,
      durationMs: wallDur,
    });
    const durationMs = speed.durationMs ?? 0;
    if (durationMs <= 0 && speed.tps == null) continue;

    const createdMs = group.prevEventMs != null && fromBoundaryMs != null ? group.prevEventMs : group.firstLineMs;
    const finishedMs = group.lastLineMs;
    const thoughts = group.thinkingTexts.length > 0 ? group.thinkingTexts : [""];
    for (const thought of thoughts) {
      reasoning.push({
        stepIndex: reasoning.length,
        thoughtKey: normalizeThoughtKey(thought),
        createdMs,
        finishedMs,
        durationMs,
        ttftMs,
        streamingMs: spanMs,
        outputTokens: group.outputTokens,
        ...(group.totalTokens > 0 ? { totalTokens: group.totalTokens } : {}),
        tps: speed.tps,
      });
    }
  }

  tools.sort((a, b) => a.stepIndex - b.stepIndex);
  return { available: true, reasoning, tools, ...(models.length > 0 ? { models } : {}) };
}

function locateClaudeFile(agent: ProviderAgentRef): string | null {
  const sessionId = agent.sessionId;
  if (!sessionId || !VALID_SESSION_ID_RE.test(sessionId)) return null;
  const claudeDir = resolve(process.env.CLAUDE_CONFIG_DIR?.trim() || join(homedir(), ".claude"));
  const projects = join(claudeDir, "projects");

  const resolveInProject = (projDir: string): string | null => {
    if (agent.subagentId) {
      if (!isSafeSubagentSegment(agent.subagentId)) return null;
      const subDir = join(projDir, sessionId, "subagents");
      for (const name of [`agent-${agent.subagentId}.jsonl`, `${agent.subagentId}.jsonl`]) {
        const candidate = join(subDir, name);
        if (existsSync(candidate)) return candidate;
      }
      return null;
    }
    const candidate = join(projDir, `${sessionId}.jsonl`);
    return existsSync(candidate) ? candidate : null;
  };

  if (agent.cwd) {
    const hit = resolveInProject(join(projects, claudeProjectName(agent.cwd)));
    if (hit) return hit;
  }
  try {
    if (!existsSync(projects)) return null;
    for (const entry of readdirSync(projects, { withFileTypes: true })) {
      if (!entry.isDirectory()) continue;
      const hit = resolveInProject(join(projects, entry.name));
      if (hit) return hit;
    }
  } catch {
    /* ignore */
  }
  return null;
}

export function readClaudeStepTelemetry(agent: ProviderAgentRef): StepTelemetryResponse {
  const path = locateClaudeFile(agent);
  if (!path) return { available: true, reasoning: [], tools: [] };
  const stamp = `${path}|${fileStamp(path)}`;
  const cacheKey = `claude:${path}`;
  const cached = getCached(cacheKey, stamp);
  if (cached) return cached;
  const text = readBoundedFile(path);
  if (!text) return { available: true, reasoning: [], tools: [] };
  return setCached(cacheKey, stamp, parseClaudeStepTelemetry(text));
}

// ==========================================================================
// 5. OpenCode (opencode.db: message + part)
// ==========================================================================

export interface OpenCodeMessageRow {
  id: string;
  time_created: number | null;
  time_updated: number | null;
  data: string;
}

export interface OpenCodePartRow {
  id: string;
  message_id: string;
  time_created: number | null;
  time_updated: number | null;
  data: string;
}

export function parseOpenCodeStepTelemetry(
  messages: readonly OpenCodeMessageRow[],
  parts: readonly OpenCodePartRow[],
): StepTelemetryResponse {
  const msgStats = new Map<string, { outputTokens: number; totalTokens: number; createdMs: number; updatedMs: number }>();
  const models: StepModelInfo[] = [];
  for (const row of messages) {
    try {
      const data = JSON.parse(row.data) as {
        role?: string;
        modelID?: unknown;
        providerID?: unknown;
        variant?: unknown;
        tokens?: {
          total?: unknown;
          input?: unknown;
          output?: unknown;
          reasoning?: unknown;
          cache?: { read?: unknown; write?: unknown };
        };
      };
      if (data.role !== "assistant") continue;
      const createdMs = parseTs(row.time_created) ?? 0;
      const updatedMs = parseTs(row.time_updated) ?? 0;
      const model = formatProviderModel(nonEmptyString(data.providerID), nonEmptyString(data.modelID));
      const variant = nonEmptyString(data.variant);
      if (model) {
        models.push({
          at: updatedMs || createdMs,
          model,
          ...(variant ? { thinkingOptionId: variant } : {}),
        });
      }
      const out = (nonNegNum(data.tokens?.output) ?? 0) + (nonNegNum(data.tokens?.reasoning) ?? 0);
      const total =
        nonNegNum(data.tokens?.total) ??
        (nonNegNum(data.tokens?.input) ?? 0) +
          (nonNegNum(data.tokens?.cache?.read) ?? 0) +
          (nonNegNum(data.tokens?.cache?.write) ?? 0) +
          out;
      msgStats.set(row.id, {
        outputTokens: out,
        totalTokens: total,
        createdMs,
        updatedMs,
      });
    } catch {
      /* ignore */
    }
  }

  const reasoning: ReasoningStepMetric[] = [];
  const tools: ToolStepMetric[] = [];
  let idx = 0;

  for (const row of parts) {
    let data: {
      type?: string;
      text?: string;
      callID?: string;
      tool?: string;
      time?: { start?: unknown; end?: unknown };
      state?: {
        input?: unknown;
        time?: { start?: unknown; end?: unknown };
      };
    };
    try {
      data = JSON.parse(row.data);
    } catch {
      continue;
    }

    if (data.type === "reasoning") {
      const startMs = parseTs(data.time?.start) ?? parseTs(row.time_created) ?? 0;
      const endMs = parseTs(data.time?.end) ?? parseTs(row.time_updated) ?? startMs;
      const partDur = Math.max(0, endMs - startMs);
      const msg = msgStats.get(row.message_id);
      const msgDur =
        msg && msg.updatedMs > msg.createdMs ? msg.updatedMs - msg.createdMs : 0;
      const ttftMs =
        msg && msg.createdMs > 0 && startMs > msg.createdMs && startMs - msg.createdMs < 600_000
          ? startMs - msg.createdMs
          : null;
      const durationMs = partDur > 0 ? partDur : msgDur;
      const outputTokens = msg?.outputTokens ?? 0;
      const totalTokens = msg?.totalTokens ?? outputTokens;
      const speed = resolveStepTps({
        outputTokens,
        ttftMs,
        durationMs: msgDur > 0 ? msgDur : durationMs > 0 ? durationMs : null,
      });
      if (durationMs <= 0 && speed.tps == null && totalTokens <= 0) continue;
      reasoning.push({
        stepIndex: idx++,
        thoughtKey: normalizeThoughtKey(data.text ?? ""),
        createdMs: startMs,
        finishedMs: endMs,
        durationMs,
        ttftMs,
        streamingMs: null,
        outputTokens,
        ...(totalTokens > 0 ? { totalTokens } : {}),
        tps: speed.tps,
      });
      continue;
    }

    if (data.type === "tool") {
      const callId = typeof data.callID === "string" ? data.callID.trim() : "";
      const startMs = parseTs(data.state?.time?.start) ?? parseTs(row.time_created) ?? 0;
      const endMs = parseTs(data.state?.time?.end) ?? parseTs(row.time_updated) ?? startMs;
      const durationMs = Math.max(0, endMs - startMs);
      const name = typeof data.tool === "string" && data.tool ? data.tool : "tool";
      tools.push({
        stepIndex: idx++,
        ...(callId ? { callId } : {}),
        name,
        family: normalizeToolFamily(name),
        targetHint: extractHintFromArgs(data.state?.input),
        startedMs: startMs,
        completedMs: endMs,
        durationMs,
      });
    }
  }

  return { available: true, reasoning, tools, ...(models.length > 0 ? { models } : {}) };
}

function candidateOpenCodeDbPaths(): string[] {
  const home = homedir();
  const paths: string[] = [];
  const push = (p: string | undefined) => {
    if (!p) return;
    const resolved = resolve(p);
    if (!paths.includes(resolved)) paths.push(resolved);
  };
  if (process.env.XDG_DATA_HOME?.trim()) {
    push(join(process.env.XDG_DATA_HOME.trim(), "opencode", "opencode.db"));
  }
  push(join(home, ".local", "share", "opencode", "opencode.db"));
  push(join(home, ".paseo", "opencode-home", ".local", "share", "opencode", "opencode.db"));
  return paths;
}

export function readOpenCodeStepTelemetry(sessionId: string): StepTelemetryResponse {
  if (!VALID_SESSION_ID_RE.test(sessionId)) return { available: true, reasoning: [], tools: [] };
  const dbPath = candidateOpenCodeDbPaths().find((p) => existsSync(p));
  if (!dbPath) return { available: true, reasoning: [], tools: [] };

  const stamp = [dbPath, fileStamp(dbPath), fileStamp(`${dbPath}-wal`)].join("|");
  const cacheKey = `opencode:${sessionId}`;
  const cached = getCached(cacheKey, stamp);
  if (cached) return cached;

  const sqlite = loadSqliteModule();
  if (!sqlite) return { available: true, reasoning: [], tools: [] };

  const raw = withReadOnlySqlite(sqlite, dbPath, (db) => {
    const messages = db
      .prepare("SELECT id, time_created, time_updated, data FROM message WHERE session_id = ? ORDER BY time_created ASC")
      .all(sessionId) as unknown as OpenCodeMessageRow[];
    const parts = db
      .prepare(
        "SELECT id, message_id, time_created, time_updated, data FROM part WHERE session_id = ? AND (data LIKE '%\"type\":\"reasoning\"%' OR data LIKE '%\"type\":\"tool\"%') ORDER BY time_created ASC",
      )
      .all(sessionId) as unknown as OpenCodePartRow[];
    return { messages, parts };
  });

  if (!raw) return { available: true, reasoning: [], tools: [] };
  return setCached(cacheKey, stamp, parseOpenCodeStepTelemetry(raw.messages, raw.parts));
}

// ==========================================================================
// Unified dispatcher for non-AGY providers
// ==========================================================================

export function readNonAgyStepTelemetry(agent: ProviderAgentRef): StepTelemetryResponse {
  const kind = normalizeProviderKind(agent.provider);
  switch (kind) {
    case "omp":
    case "pi":
      return readOmpPiStepTelemetry(agent);
    case "devin": {
      const targetId = agent.subagentId ?? agent.sessionId;
      return targetId ? readDevinStepTelemetry(targetId) : { available: true, reasoning: [], tools: [] };
    }
    case "codex":
      return readCodexStepTelemetry(agent);
    case "claude":
      return readClaudeStepTelemetry(agent);
    case "opencode": {
      const targetId = agent.subagentId ?? agent.sessionId;
      return targetId ? readOpenCodeStepTelemetry(targetId) : { available: true, reasoning: [], tools: [] };
    }
    default:
      return { available: false, reasoning: [], tools: [] };
  }
}
