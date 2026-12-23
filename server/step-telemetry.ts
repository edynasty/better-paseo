import {
  closeSync,
  existsSync,
  lstatSync,
  mkdtempSync,
  openSync,
  readdirSync,
  readFileSync,
  readSync,
  rmSync,
  statSync,
  writeSync,
} from "node:fs";
import { createRequire } from "node:module";
import { homedir, tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import type { PluginServerContext } from "@getpaseo/plugin/server";
import {
  normalizeThoughtKey,
  normalizeToolFamily,
  parseProviderSubagentAgentId,
  stepTelemetryRpc,
  type ReasoningStepMetric,
  type StepModelInfo,
  type StepTelemetryResponse,
  type ToolStepMetric,
} from "../shared/step-telemetry-rpc";

import { withWorkspaceApi } from "./tasks/provider-subagents";

import {
  extractPersistenceIds,
  isSupportedTelemetryProvider,
  readNonAgyStepTelemetry,
  type ProviderAgentRef,
} from "./step-telemetry-providers";

export type SqliteModule = typeof import("node:sqlite");
export type DatabaseSyncInstance = InstanceType<SqliteModule["DatabaseSync"]>;
type ProtoValue = number | Uint8Array;
type ProtoFieldMap = Map<number, ProtoValue[]>;

const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const VALID_CONV_ID_RE = /^[a-zA-Z0-9][a-zA-Z0-9_-]{0,127}$/;
const MAX_STAGE_BYTES = 256 * 1024 * 1024;
const STAGE_CHUNK_BYTES = 64 * 1024;
const ROLLBACK_HEADER_BYTES = 28;
const MAX_STAGE_ATTEMPTS = 3;
const MAX_TRANSCRIPT_BYTES = 48 * 1024 * 1024;
const MAX_CACHE_ENTRIES = 64;

let sqliteModule: SqliteModule | null | undefined;
export function loadSqliteModule(): SqliteModule | null {
  if (sqliteModule !== undefined) return sqliteModule;
  try {
    const builtin = (process as unknown as { getBuiltinModule?: (id: string) => unknown }).getBuiltinModule?.(
      "node:sqlite",
    ) as SqliteModule | undefined;
    if (builtin?.DatabaseSync) {
      sqliteModule = builtin;
      return sqliteModule;
    }
    const req = createRequire(import.meta.url);
    const mod = req("node:sqlite") as SqliteModule;
    sqliteModule = mod?.DatabaseSync ? mod : null;
  } catch {
    sqliteModule = null;
  }
  return sqliteModule;
}

// --- Minimal protobuf wire decoder ----------------------------------------

function toUint8Array(input: Uint8Array | ArrayBuffer | Buffer | null | undefined): Uint8Array | null {
  if (!input) return null;
  if (input instanceof Uint8Array) return input;
  if (input instanceof ArrayBuffer) return new Uint8Array(input);
  return null;
}

function readVarint(bytes: Uint8Array, offset: number): { value: number; next: number } | null {
  let value = 0;
  let factor = 1;
  let pos = offset;
  while (pos < bytes.length && pos - offset < 10) {
    const byte = bytes[pos++]!;
    value += (byte & 0x7f) * factor;
    if ((byte & 0x80) === 0) return { value, next: pos };
    factor *= 128;
  }
  return null;
}

function decodeProtoFields(input: Uint8Array | ArrayBuffer | Buffer | null | undefined): ProtoFieldMap {
  const map: ProtoFieldMap = new Map();
  const bytes = toUint8Array(input);
  if (!bytes || bytes.length === 0) return map;

  let pos = 0;
  while (pos < bytes.length) {
    const tag = readVarint(bytes, pos);
    if (!tag || tag.value <= 0) break;
    pos = tag.next;

    const fieldNumber = Math.floor(tag.value / 8);
    const wireType = tag.value % 8;
    if (fieldNumber <= 0) break;

    let entry: ProtoValue;
    if (wireType === 0) {
      const val = readVarint(bytes, pos);
      if (!val) break;
      pos = val.next;
      entry = val.value;
    } else if (wireType === 1) {
      if (pos + 8 > bytes.length) break;
      entry = bytes.subarray(pos, pos + 8);
      pos += 8;
    } else if (wireType === 2) {
      const len = readVarint(bytes, pos);
      if (!len || len.value < 0 || len.next + len.value > bytes.length) break;
      pos = len.next;
      entry = bytes.subarray(pos, pos + len.value);
      pos += len.value;
    } else if (wireType === 5) {
      if (pos + 4 > bytes.length) break;
      entry = bytes.subarray(pos, pos + 4);
      pos += 4;
    } else {
      break;
    }

    const list = map.get(fieldNumber);
    if (list) list.push(entry);
    else map.set(fieldNumber, [entry]);
  }
  return map;
}

function firstField(map: ProtoFieldMap | null | undefined, fieldNumber: number): ProtoValue | undefined;
function firstField(map: ProtoFieldMap | null | undefined, fieldNumber: number, fallback: number): number;
function firstField(
  map: ProtoFieldMap | null | undefined,
  fieldNumber: number,
  fallback?: number,
): ProtoValue | number | undefined {
  if (!map) return fallback;
  const values = map.get(fieldNumber);
  if (!values || values.length === 0) return fallback;
  return values[0];
}

function nestedField(map: ProtoFieldMap | null | undefined, fieldNumber: number): ProtoFieldMap {
  const val = firstField(map, fieldNumber);
  if (!val || typeof val === "number") return new Map();
  return decodeProtoFields(val);
}

function decodeProtoString(value: ProtoValue | undefined): string {
  if (!value || typeof value === "number" || value.length === 0) return "";
  return Buffer.from(value).toString("utf8").trim();
}

const AGY_DISPLAY_EFFORT_RE = /\s*\((minimal|low|medium|high|xhigh|extra\s*high|max)\)\s*$/i;
const AGY_MODEL_EFFORT_RE = /-(minimal|low|medium|high|xhigh|max)$/i;

function normalizeAgyEffort(raw: string): string {
  const lower = raw.trim().toLowerCase().replace(/\s+/g, "");
  return lower === "extrahigh" ? "xhigh" : lower;
}

/**
 * Extracts a clean display label and thinking effort level from AGY `gen_metadata`
 * fields without stripping non-effort parentheticals such as `(Neon)` or `(Carbon)`.
 */
export function parseAgyModelAndEffort(
  rawModel: string | null | undefined,
  displayName?: string | null,
): { model: string; modelLabel?: string; thinkingOptionId?: string | null } | null {
  const raw = (rawModel ?? "").trim();
  const disp = (displayName ?? "").trim();
  const model = raw || disp;
  if (!model) return null;

  let modelLabel: string | undefined;
  let thinkingOptionId: string | undefined;

  if (disp) {
    const match = disp.match(AGY_DISPLAY_EFFORT_RE);
    if (match) {
      thinkingOptionId = normalizeAgyEffort(match[1]!);
      const stripped = disp.slice(0, match.index).trim();
      if (stripped) modelLabel = stripped;
    } else {
      modelLabel = disp;
    }
  }

  if (thinkingOptionId === undefined && raw) {
    const match = raw.match(AGY_MODEL_EFFORT_RE);
    if (match) {
      thinkingOptionId = normalizeAgyEffort(match[1]!);
    }
  }

  return {
    model,
    ...(modelLabel ? { modelLabel } : {}),
    ...(thinkingOptionId !== undefined ? { thinkingOptionId } : {}),
  };
}

function decodeMilliseconds(durationValue: ProtoValue | undefined): number | null {
  if (!durationValue || typeof durationValue === "number" || durationValue.length === 0) return null;
  const d = decodeProtoFields(durationValue);
  if (!d.has(1) && !d.has(2)) return null;
  const rawSeconds = firstField(d, 1);
  const rawNanos = firstField(d, 2);
  const seconds = typeof rawSeconds === "number" ? rawSeconds : 0;
  const nanos = typeof rawNanos === "number" ? rawNanos : 0;
  const total = seconds * 1000 + Math.round(nanos / 1_000_000);
  return Number.isFinite(total) ? total : null;
}

function decodePackedVarints(value: Uint8Array | number): number[] {
  if (typeof value === "number") return [value];
  const indices: number[] = [];
  let index = 0;
  let shift = 0;
  for (const byte of value) {
    index |= (byte & 127) << shift;
    if (byte & 128) shift += 7;
    else {
      indices.push(index);
      index = 0;
      shift = 0;
    }
  }
  return indices;
}

// --- Speed calculation (aligned with agy-telemetry) -----------------------

function isBufferedTailFlush(
  outputTokens: number,
  streamingMs: number | null | undefined,
  durationMs: number | null | undefined,
): boolean {
  return Boolean(
    durationMs != null &&
      durationMs > 0 &&
      streamingMs != null &&
      streamingMs < 1500 &&
      streamingMs / durationMs < 0.06 &&
      outputTokens >= 500,
  );
}

export function resolveStepTps(input: {
  outputTokens?: number | null;
  ttftMs?: number | null;
  streamingMs?: number | null;
  durationMs?: number | null;
}): { durationMs: number | null; tps: number | null } {
  const outTok = typeof input.outputTokens === "number" && Number.isFinite(input.outputTokens) ? input.outputTokens : 0;
  const ttft = typeof input.ttftMs === "number" && Number.isFinite(input.ttftMs) ? input.ttftMs : null;
  const stream = typeof input.streamingMs === "number" && Number.isFinite(input.streamingMs) ? input.streamingMs : null;
  const resolvedDurationMs =
    typeof input.durationMs === "number" && Number.isFinite(input.durationMs) && input.durationMs > 0
      ? input.durationMs
      : ttft != null && stream != null && ttft + stream > 0
        ? ttft + stream
        : null;
  const bufferedTail = isBufferedTailFlush(outTok, stream, resolvedDurationMs);
  const isStreamed = Boolean(stream != null && stream >= 500 && outTok >= 20 && !bufferedTail);
  const tpsDurationMs = isStreamed ? stream : resolvedDurationMs;
  const tps =
    outTok > 0 && tpsDurationMs != null && tpsDurationMs > 0
      ? Number(((outTok * 1000) / tpsDurationMs).toFixed(1))
      : null;
  return { durationMs: resolvedDurationMs, tps };
}

// --- Read-only SQLite snapshot helper -------------------------------------

interface SourceState {
  sig: string;
  mtimeMs: number;
  size: number;
}

function getSourceState(filePath: string): SourceState | "missing" | null {
  try {
    const s = statSync(filePath);
    if (!s.isFile()) return null;
    return { sig: `${s.dev}:${s.ino}:${s.size}:${s.mtimeMs}:${s.ctimeMs}`, mtimeMs: s.mtimeMs, size: s.size };
  } catch (err) {
    const code = (err as NodeJS.ErrnoException)?.code;
    return code === "ENOENT" || code === "ENOTDIR" ? "missing" : null;
  }
}

function rollbackJournalActive(journalPath: string): { active: boolean; sig: string | null } {
  let st;
  try {
    st = lstatSync(journalPath);
  } catch (err) {
    const code = (err as NodeJS.ErrnoException)?.code;
    return code === "ENOENT" || code === "ENOTDIR" ? { active: false, sig: "missing" } : { active: true, sig: null };
  }
  if (!st.isFile()) return { active: true, sig: null };
  const sig = `${st.dev}:${st.ino}:${st.size}:${st.mtimeMs}:${st.ctimeMs}`;
  if (st.size === 0) return { active: false, sig };
  if (st.size < ROLLBACK_HEADER_BYTES) return { active: true, sig };
  const buf = Buffer.alloc(ROLLBACK_HEADER_BYTES);
  let fd: number | undefined;
  try {
    fd = openSync(journalPath, "r");
    if (readSync(fd, buf, 0, ROLLBACK_HEADER_BYTES, 0) < ROLLBACK_HEADER_BYTES) return { active: true, sig };
  } catch {
    return { active: true, sig: null };
  } finally {
    if (fd !== undefined) {
      try { closeSync(fd); } catch { /* ignore */ }
    }
  }
  return { active: buf.some((b) => b !== 0), sig };
}

function copyFileBounded(src: string, dest: string, maxBytes: number): number {
  let inFd: number | undefined;
  let outFd: number | undefined;
  let copied = 0;
  const buf = Buffer.allocUnsafe(Math.min(STAGE_CHUNK_BYTES, Math.max(1024, maxBytes + 1)));
  try {
    inFd = openSync(src, "r");
    outFd = openSync(dest, "w", 0o600);
    while (true) {
      const toRead = Math.min(buf.length, Math.max(1, maxBytes - copied + 1));
      const n = readSync(inFd, buf, 0, toRead, null);
      if (n <= 0) break;
      copied += n;
      if (copied > maxBytes) throw new Error("SQLite stage byte budget exceeded");
      let offset = 0;
      while (offset < n) offset += writeSync(outFd, buf, offset, n - offset);
    }
    return copied;
  } finally {
    if (inFd !== undefined) { try { closeSync(inFd); } catch { /* ignore */ } }
    if (outFd !== undefined) { try { closeSync(outFd); } catch { /* ignore */ } }
  }
}

export function withReadOnlySqlite<T>(
  sqlite: SqliteModule,
  dbPath: string,
  fn: (db: DatabaseSyncInstance) => T,
): T | null {
  const walPath = `${dbPath}-wal`;
  const shmPath = `${dbPath}-shm`;
  const journalPath = `${dbPath}-journal`;

  for (let attempt = 0; attempt < MAX_STAGE_ATTEMPTS; attempt++) {
    const journalInitial = rollbackJournalActive(journalPath);
    if (journalInitial.active) continue;
    const dbBefore = getSourceState(dbPath);
    const walBefore = getSourceState(walPath);
    if (!dbBefore || dbBefore === "missing" || !walBefore) return null;

    const hasActiveWal = walBefore !== "missing" && walBefore.size > 0;
    if (!hasActiveWal) {
      const uri = `${pathToFileURL(dbPath).href}?mode=ro&immutable=1`;
      let db: DatabaseSyncInstance | undefined;
      try {
        db = new sqlite.DatabaseSync(uri, { readOnly: true });
        const result = fn(db);
        const journalAfter = rollbackJournalActive(journalPath);
        const walAfter = getSourceState(walPath);
        const dbAfter = getSourceState(dbPath);
        if (
          !journalAfter.active &&
          journalAfter.sig === journalInitial.sig &&
          walAfter &&
          (walAfter === "missing" || walAfter.size === 0) &&
          dbAfter &&
          dbAfter !== "missing" &&
          dbAfter.sig === dbBefore.sig
        ) {
          return result;
        }
        continue;
      } catch {
        // Fall through to staging.
      } finally {
        try { db?.close(); } catch { /* ignore */ }
      }
    }

    if (hasActiveWal && existsSync(shmPath)) {
      let db: DatabaseSyncInstance | undefined;
      try {
        db = new sqlite.DatabaseSync(dbPath, { readOnly: true, timeout: 1000 });
        db.prepare("PRAGMA schema_version").get();
        return fn(db);
      } catch {
        // Fall through to staging.
      } finally {
        try { db?.close(); } catch { /* ignore */ }
      }
    }

    const walSize = walBefore === "missing" ? 0 : walBefore.size;
    if (dbBefore.size + walSize > MAX_STAGE_BYTES) return null;

    const stageDir = mkdtempSync(join(tmpdir(), "bp-step-tel-"));
    const stagedPath = join(stageDir, "db.sqlite");
    const stagedWalPath = `${stagedPath}-wal`;
    let db: DatabaseSyncInstance | undefined;
    try {
      copyFileBounded(dbPath, stagedPath, MAX_STAGE_BYTES);
      if (walBefore !== "missing") {
        copyFileBounded(walPath, stagedWalPath, MAX_STAGE_BYTES - dbBefore.size);
      }
      db = new sqlite.DatabaseSync(stagedPath);
      db.exec("PRAGMA query_only=ON; PRAGMA busy_timeout=1000;");
      return fn(db);
    } catch {
      /* retry safely */
    } finally {
      try { db?.close(); } catch { /* ignore */ }
      try { rmSync(stageDir, { recursive: true, force: true }); } catch { /* ignore */ }
    }
  }
  return null;
}

// --- AGY directory discovery & persistence parsing ------------------------

export function isAntigravityProvider(provider: string | null | undefined): boolean {
  const norm = String(provider ?? "").trim().toLowerCase();
  return norm === "antigravity" || norm.includes("antigravity");
}

export function conversationIdFromPersistence(persistence: unknown): string | null {
  if (!persistence) return null;
  if (typeof persistence === "string") {
    const trimmed = persistence.trim();
    return trimmed || null;
  }
  if (typeof persistence !== "object") return null;

  const record = persistence as Record<string, unknown>;
  const meta =
    record.metadata && typeof record.metadata === "object"
      ? (record.metadata as Record<string, unknown>)
      : undefined;

  const candidates: unknown[] = [];
  const pushHandle = (handle: unknown) => {
    const data =
      handle && typeof handle === "object" ? ((handle as { data?: Record<string, unknown> }).data ?? null) : null;
    if (data) candidates.push(data.sessionId, data.conversationId);
  };

  pushHandle(meta?.pluginProviderPersistence);
  for (const handle of [record.sessionId, record.nativeHandle]) {
    if (typeof handle === "string" && handle.startsWith("plugin:")) {
      try { pushHandle(JSON.parse(handle.slice(7))); } catch { /* ignore */ }
    }
  }
  candidates.push(
    record.conversationId,
    record.nativeHandle,
    record.sessionId,
    meta?.conversationId,
    meta?.nativeHandle,
    meta?.sessionId,
  );

  const strings = candidates.filter((v): v is string => typeof v === "string");
  return strings.find((v) => UUID_RE.test(v)) ?? strings.map((v) => v.trim()).find(Boolean) ?? null;
}

function candidateAgyDataDirs(): string[] {
  const dirs: string[] = [];
  const push = (dir: string | undefined) => {
    if (!dir) return;
    const resolved = resolve(dir);
    if (!dirs.includes(resolved)) dirs.push(resolved);
  };
  push(process.env.ANTIGRAVITY_CLI_DATA_DIR?.trim());
  push(process.env.ANTIGRAVITY_APP_DATA_DIR?.trim());
  const home = homedir();
  push(join(home, ".gemini", "antigravity-cli"));
  push(join(home, ".gemini", "antigravity"));
  const profilesDir = join(home, ".paseo", "plugin-data", "antigravity-accounts", "profiles");
  try {
    if (existsSync(profilesDir)) {
      for (const entry of readdirSync(profilesDir, { withFileTypes: true })) {
        if (!entry.isDirectory()) continue;
        push(join(profilesDir, entry.name, "home", ".gemini", "antigravity-cli"));
      }
    }
  } catch {
    /* ignore */
  }
  return dirs;
}

function locateConversationArtifacts(
  conversationId: string,
): { dbPath: string | null; transcriptPath: string | null } | null {
  if (!VALID_CONV_ID_RE.test(conversationId)) return null;
  let dbPath: string | null = null;
  let transcriptPath: string | null = null;
  for (const dir of candidateAgyDataDirs()) {
    if (!dbPath) {
      const dbCandidate = join(dir, "conversations", `${conversationId}.db`);
      if (existsSync(dbCandidate)) dbPath = dbCandidate;
    }
    if (!transcriptPath) {
      const trCandidate = join(dir, "brain", conversationId, ".system_generated", "logs", "transcript.jsonl");
      if (existsSync(trCandidate)) transcriptPath = trCandidate;
    }
    if (dbPath && transcriptPath) break;
  }
  if (!dbPath && !transcriptPath) return null;
  return { dbPath, transcriptPath };
}

// --- Parsing DB + transcript into per-step telemetry ----------------------

interface RawGeneration {
  stepIndices: number[];
  outputTokens: number;
  totalTokens?: number;
  ttftMs: number | null;
  streamingMs: number | null;
  model?: string;
  displayName?: string;
}

interface RawStepTiming {
  createdMs: number | null;
  viewableMs: number | null;
  finishedMs: number | null;
  completedMs: number | null;
  startedMs: number | null;
}

interface TranscriptStep {
  step_index?: number;
  type?: string;
  created_at?: string;
  thinking?: string;
  model?: string;
  output_tokens?: number;
  content?: string;
  tool_calls?: Array<{ name?: string; args?: Record<string, unknown> }>;
}

function parseContentTime(content: string, label: string): number | null {
  const m = content.match(new RegExp(`${label}:\\s*([^\\r\\n]+)`));
  if (!m) return null;
  const ms = Date.parse(m[1]!.trim());
  return Number.isFinite(ms) ? ms : null;
}

function cleanArgString(value: unknown): string {
  if (typeof value !== "string") return "";
  let s = value.trim();
  if ((s.startsWith('"') && s.endsWith('"')) || (s.startsWith("'") && s.endsWith("'"))) {
    try {
      const parsed = JSON.parse(s);
      if (typeof parsed === "string") s = parsed;
    } catch {
      s = s.slice(1, -1);
    }
  }
  return s.replace(/\s+/g, " ").trim().slice(0, 140).toLowerCase();
}

function extractArgHint(args: Record<string, unknown> | undefined): string {
  if (!args || typeof args !== "object") return "";
  for (const key of ["CommandLine", "command", "Path", "path", "file_path", "pattern", "query", "url", "ToolName", "toolSummary"]) {
    const hint = cleanArgString(args[key]);
    if (hint) return hint;
  }
  for (const val of Object.values(args)) {
    const hint = cleanArgString(val);
    if (hint) return hint;
  }
  return "";
}

export function readDbStepData(db: DatabaseSyncInstance): {
  generations: RawGeneration[];
  times: Map<number, RawStepTiming>;
} {
  const generations: RawGeneration[] = [];
  const times = new Map<number, RawStepTiming>();

  try {
    for (const row of db.prepare("SELECT idx, data FROM gen_metadata ORDER BY idx").all() as Array<{
      idx: number;
      data: Uint8Array;
    }>) {
      try {
        const generation = decodeProtoFields(row.data);
        const chat = nestedField(generation, 1);
        const usage = nestedField(chat, 4);
        const stepIndices: number[] = [];
        for (const rawStep of generation.get(2) ?? []) {
          stepIndices.push(...decodePackedVarints(rawStep));
        }
        const inputTokens = firstField(usage, 2, 0);
        const outputTokens = firstField(usage, 3, 0);
        const cacheReadTokens = firstField(usage, 5, 0);
        const responseModel = decodeProtoString(firstField(chat, 19));
        const displayName = decodeProtoString(firstField(chat, 21));
        const configModelId = decodeProtoString(firstField(nestedField(generation, 3), 28));
        const model = responseModel || configModelId || undefined;
        generations.push({
          stepIndices,
          outputTokens,
          totalTokens: inputTokens + cacheReadTokens + outputTokens,
          ttftMs: decodeMilliseconds(firstField(chat, 11)),
          streamingMs: decodeMilliseconds(firstField(chat, 12)),
          ...(model ? { model } : {}),
          ...(displayName ? { displayName } : {}),
        });
      } catch {
        /* ignore malformed generation */
      }
    }
  } catch {
    /* table missing */
  }

  try {
    for (const row of db.prepare("SELECT idx, metadata FROM steps ORDER BY idx").all() as Array<{
      idx: number;
      metadata: Uint8Array;
    }>) {
      try {
        const f = decodeProtoFields(row.metadata);
        times.set(row.idx, {
          createdMs: decodeMilliseconds(firstField(f, 1)),
          viewableMs: decodeMilliseconds(firstField(f, 6)),
          finishedMs: decodeMilliseconds(firstField(f, 7)),
          completedMs: decodeMilliseconds(firstField(f, 8)),
          startedMs: decodeMilliseconds(firstField(f, 32)),
        });
      } catch {
        /* ignore malformed step metadata */
      }
    }
  } catch {
    /* table missing */
  }

  return { generations, times };
}

export function combineStepTelemetry(
  dbData: { generations: readonly RawGeneration[]; times: ReadonlyMap<number, RawStepTiming> } | null,
  transcriptText: string | null,
): StepTelemetryResponse {
  const generations = dbData?.generations ?? [];
  const times = dbData?.times ?? new Map<number, RawStepTiming>();

  const genByPlannerStep = new Map<number, RawGeneration>();
  for (const gen of generations) {
    if (gen.stepIndices.length > 0) {
      const firstStep = gen.stepIndices[0]!;
      if (!genByPlannerStep.has(firstStep)) genByPlannerStep.set(firstStep, gen);
    }
  }

  const steps: TranscriptStep[] = [];
  if (transcriptText) {
    for (const line of transcriptText.split("\n")) {
      if (!line.trim()) continue;
      try {
        const parsed = JSON.parse(line);
        if (parsed && typeof parsed === "object") steps.push(parsed as TranscriptStep);
      } catch {
        /* ignore partial line while streaming */
      }
    }
  }

  const reasoning: ReasoningStepMetric[] = [];
  const tools: ToolStepMetric[] = [];
  const models: StepModelInfo[] = [];
  const coveredPlannerSteps = new Set<number>();

  for (let i = 0; i < steps.length; i++) {
    const step = steps[i]!;
    if (step.type !== "PLANNER_RESPONSE") continue;
    const stepIdx = typeof step.step_index === "number" ? step.step_index : -1;
    const gen = stepIdx >= 0 ? genByPlannerStep.get(stepIdx) : undefined;
    const timing = stepIdx >= 0 ? times.get(stepIdx) : undefined;

    const createdFromTranscript = typeof step.created_at === "string" ? Date.parse(step.created_at) : NaN;
    const createdMs =
      timing?.createdMs ??
      (Number.isFinite(createdFromTranscript) ? createdFromTranscript : null);
    const finishedMs = timing?.finishedMs ?? timing?.completedMs ?? null;
    const wallDurationMs =
      createdMs != null && finishedMs != null && finishedMs >= createdMs ? finishedMs - createdMs : null;

    const outputTokens =
      (gen?.outputTokens && gen.outputTokens > 0 ? gen.outputTokens : null) ??
      (typeof step.output_tokens === "number" && step.output_tokens > 0 ? step.output_tokens : 0);
    const totalTokens = gen?.totalTokens && gen.totalTokens > 0 ? gen.totalTokens : outputTokens;

    const speed = resolveStepTps({
      outputTokens,
      ttftMs: gen?.ttftMs ?? null,
      streamingMs: gen?.streamingMs ?? null,
      durationMs: wallDurationMs,
    });

    const resolvedDur = speed.durationMs ?? 0;
    const resolvedCreated = createdMs ?? (finishedMs != null ? finishedMs - resolvedDur : 0);
    const resolvedFinished = finishedMs ?? resolvedCreated + resolvedDur;
    const parsedModel = parseAgyModelAndEffort(gen?.model ?? step.model, gen?.displayName);
    if (parsedModel) {
      models.push({
        at: resolvedFinished || resolvedCreated,
        model: parsedModel.model,
        ...(parsedModel.modelLabel ? { modelLabel: parsedModel.modelLabel } : {}),
        ...(parsedModel.thinkingOptionId !== undefined ? { thinkingOptionId: parsedModel.thinkingOptionId } : {}),
      });
    }

    const thoughtKey = normalizeThoughtKey(step.thinking);
    if (stepIdx >= 0 && (thoughtKey || speed.durationMs != null || speed.tps != null || totalTokens > 0)) {
      if (resolvedDur > 0 || speed.tps != null || totalTokens > 0) {
        coveredPlannerSteps.add(stepIdx);
        reasoning.push({
          stepIndex: stepIdx,
          thoughtKey,
          createdMs: resolvedCreated,
          finishedMs: resolvedFinished,
          durationMs: resolvedDur,
          ttftMs: gen?.ttftMs ?? null,
          streamingMs: gen?.streamingMs ?? null,
          outputTokens,
          ...(totalTokens > 0 ? { totalTokens } : {}),
          tps: speed.tps,
        });
      }
    } else if (stepIdx >= 0 && parsedModel) {
      coveredPlannerSteps.add(stepIdx);
    }

    if (Array.isArray(step.tool_calls) && step.tool_calls.length > 0) {
      for (let c = 0; c < step.tool_calls.length; c++) {
        const tc = step.tool_calls[c];
        const resultStep = steps[i + 1 + c];
        const resIdx = typeof resultStep?.step_index === "number" ? resultStep.step_index : -1;
        const resTiming = resIdx >= 0 ? times.get(resIdx) : undefined;
        const content =
          resultStep?.type === "GENERIC" && typeof resultStep.content === "string" ? resultStep.content : "";
        const startedMs =
          resTiming?.startedMs ?? resTiming?.createdMs ?? (content ? parseContentTime(content, "Created At") : null);
        const completedMs =
          resTiming?.completedMs ?? resTiming?.finishedMs ?? (content ? parseContentTime(content, "Completed At") : null);
        if (startedMs != null && completedMs != null && completedMs >= startedMs) {
          const toolName = typeof tc?.name === "string" ? tc.name : "";
          tools.push({
            stepIndex: resIdx >= 0 ? resIdx : Math.max(0, stepIdx + 1 + c),
            name: toolName,
            family: normalizeToolFamily(toolName),
            targetHint: extractArgHint(tc?.args),
            startedMs,
            completedMs,
            durationMs: completedMs - startedMs,
          });
        }
      }
    }
  }

  // Fallback when transcript.jsonl is missing or lags behind SQLite: emit timing-only generation records.
  for (const gen of generations) {
    const stepIdx = gen.stepIndices[0];
    if (stepIdx === undefined || coveredPlannerSteps.has(stepIdx)) continue;
    const timing = times.get(stepIdx);
    const createdMs = timing?.createdMs ?? null;
    const finishedMs = timing?.finishedMs ?? timing?.completedMs ?? null;
    const wallDurationMs =
      createdMs != null && finishedMs != null && finishedMs >= createdMs ? finishedMs - createdMs : null;
    const speed = resolveStepTps({
      outputTokens: gen.outputTokens,
      ttftMs: gen.ttftMs,
      streamingMs: gen.streamingMs,
      durationMs: wallDurationMs,
    });
    const totalTokens = gen.totalTokens && gen.totalTokens > 0 ? gen.totalTokens : gen.outputTokens;
    const resolvedDur = speed.durationMs ?? 0;
    const resolvedCreated = createdMs ?? (finishedMs != null ? finishedMs - resolvedDur : 0);
    const resolvedFinished = finishedMs ?? resolvedCreated + resolvedDur;
    const parsedModel = parseAgyModelAndEffort(gen.model, gen.displayName);
    if (parsedModel) {
      models.push({
        at: resolvedFinished || resolvedCreated,
        model: parsedModel.model,
        ...(parsedModel.modelLabel ? { modelLabel: parsedModel.modelLabel } : {}),
        ...(parsedModel.thinkingOptionId !== undefined ? { thinkingOptionId: parsedModel.thinkingOptionId } : {}),
      });
    }
    if (resolvedDur <= 0 && speed.tps == null && totalTokens <= 0) continue;
    reasoning.push({
      stepIndex: stepIdx,
      thoughtKey: "",
      createdMs: resolvedCreated,
      finishedMs: resolvedFinished,
      durationMs: resolvedDur,
      ttftMs: gen.ttftMs,
      streamingMs: gen.streamingMs,
      outputTokens: gen.outputTokens,
      ...(totalTokens > 0 ? { totalTokens } : {}),
      tps: speed.tps,
    });
  }

  reasoning.sort((a, b) => a.stepIndex - b.stepIndex);
  tools.sort((a, b) => a.stepIndex - b.stepIndex);
  models.sort((a, b) => a.at - b.at);
  return { available: true, reasoning, tools, ...(models.length > 0 ? { models } : {}) };
}

// --- Cached reader + Paseo server registration ----------------------------

interface CacheEntry {
  stamp: string;
  response: StepTelemetryResponse;
}

const telemetryCache = new Map<string, CacheEntry>();

export function fileStamp(path: string | null): string {
  if (!path) return "";
  try {
    const s = statSync(path);
    return `${s.mtimeMs}:${s.size}`;
  } catch {
    return "";
  }
}

export function readAgyStepTelemetry(conversationId: string): StepTelemetryResponse {
  const located = locateConversationArtifacts(conversationId);
  if (!located) return { available: true, reasoning: [], tools: [] };

  const stamp = [
    located.dbPath ?? "",
    fileStamp(located.dbPath),
    fileStamp(located.dbPath ? `${located.dbPath}-wal` : null),
    located.transcriptPath ?? "",
    fileStamp(located.transcriptPath),
  ].join("|");

  const cached = telemetryCache.get(conversationId);
  if (cached && cached.stamp === stamp) return cached.response;

  let dbData: { generations: RawGeneration[]; times: Map<number, RawStepTiming> } | null = null;
  if (located.dbPath) {
    const sqlite = loadSqliteModule();
    if (sqlite) {
      dbData = withReadOnlySqlite(sqlite, located.dbPath, (db) => readDbStepData(db));
    }
  }

  let transcriptText: string | null = null;
  if (located.transcriptPath) {
    try {
      const st = statSync(located.transcriptPath);
      if (st.isFile() && st.size <= MAX_TRANSCRIPT_BYTES) {
        transcriptText = readFileSync(located.transcriptPath, "utf8");
      }
    } catch {
      /* ignore */
    }
  }

  const response = combineStepTelemetry(dbData, transcriptText);
  telemetryCache.set(conversationId, { stamp, response });
  while (telemetryCache.size > MAX_CACHE_ENTRIES) {
    const oldest = telemetryCache.keys().next().value;
    if (oldest !== undefined) telemetryCache.delete(oldest);
  }
  return response;
}

interface AgentIdentity extends ProviderAgentRef {
  conversationId: string | null;
  checkedAt: number;
}

const IDENTITY_CACHE_MAX = 500;
const MISSING_CONV_RETRY_MS = 5_000;

export function registerStepTelemetryServer(server: PluginServerContext): void {
  const identities = new Map<string, AgentIdentity>();

  server.handle(stepTelemetryRpc, async ({ agentId }, { paseo }) => {
    const now = Date.now();
    const subRef = parseProviderSubagentAgentId(agentId);
    const lookupAgentId = subRef ? subRef.parentAgentId : agentId;

    const refreshIdentity = async (): Promise<AgentIdentity | undefined> => {
      try {
        const refreshed = await withWorkspaceApi(paseo, (api) => api.agents.ref(lookupAgentId).refresh());
        const agent = refreshed?.agent as
          | { provider?: string; cwd?: string; createdAt?: string; persistence?: unknown }
          | undefined;
        if (agent?.provider) {
          const ids = extractPersistenceIds(agent.persistence);
          const next: AgentIdentity = {
            provider: agent.provider,
            cwd: typeof agent.cwd === "string" ? agent.cwd : "",
            createdAt: typeof agent.createdAt === "string" ? agent.createdAt : "",
            conversationId: conversationIdFromPersistence(agent.persistence),
            sessionId: ids.sessionId,
            nativeHandle: ids.nativeHandle,
            subagentId: subRef?.subagentId ?? null,
            checkedAt: now,
          };
          identities.set(agentId, next);
          while (identities.size > IDENTITY_CACHE_MAX) {
            const oldest = identities.keys().next().value;
            if (oldest !== undefined) identities.delete(oldest);
          }
          return next;
        }
      } catch {
        /* fall back to cached identity */
      }
      return identities.get(agentId);
    };

    let identity = identities.get(agentId);
    const missingId = identity && !identity.conversationId && !identity.sessionId && !identity.nativeHandle;
    const shouldRefresh =
      !identity ||
      (isSupportedTelemetryProvider(identity.provider) &&
        missingId &&
        now - identity.checkedAt >= MISSING_CONV_RETRY_MS);

    if (shouldRefresh) {
      identity = await refreshIdentity();
    }

    if (!identity || !isSupportedTelemetryProvider(identity.provider)) {
      return { available: false, reasoning: [], tools: [] };
    }

    const readForIdentity = (id: AgentIdentity): StepTelemetryResponse => {
      if (isAntigravityProvider(id.provider)) {
        const convId = id.subagentId ?? id.conversationId;
        if (!convId) {
          return { available: true, provider: id.provider, reasoning: [], tools: [] };
        }
        return { ...readAgyStepTelemetry(convId), provider: id.provider };
      }
      return { ...readNonAgyStepTelemetry(id), provider: id.provider };
    };

    let result = readForIdentity(identity);
    // If a session was rewound/forked (e.g. OMP nativeHandle moved) and no steps were found, refresh identity once.
    if (
      !shouldRefresh &&
      result.available &&
      result.reasoning.length === 0 &&
      result.tools.length === 0 &&
      now - identity.checkedAt >= MISSING_CONV_RETRY_MS
    ) {
      const updated = await refreshIdentity();
      if (updated) {
        result = readForIdentity(updated);
      }
    }
    return result;
  });
}
