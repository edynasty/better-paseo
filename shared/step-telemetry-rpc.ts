import { defineRpc } from "@getpaseo/plugin";
import { z } from "zod";

export const reasoningStepMetricSchema = z.object({
  stepIndex: z.number().int().nonnegative(),
  thoughtKey: z.string(),
  createdMs: z.number(),
  finishedMs: z.number(),
  durationMs: z.number().nonnegative(),
  ttftMs: z.number().nonnegative().nullable(),
  streamingMs: z.number().nonnegative().nullable(),
  outputTokens: z.number().nonnegative(),
  totalTokens: z.number().nonnegative().optional(),
  tps: z.number().positive().nullable(),
});
export type ReasoningStepMetric = z.output<typeof reasoningStepMetricSchema>;

export const toolStepMetricSchema = z.object({
  stepIndex: z.number().int().nonnegative(),
  callId: z.string().optional(),
  name: z.string(),
  family: z.string(),
  targetHint: z.string(),
  startedMs: z.number(),
  completedMs: z.number(),
  durationMs: z.number().nonnegative(),
});
export type ToolStepMetric = z.output<typeof toolStepMetricSchema>;

export const stepTelemetryResponseSchema = z.object({
  available: z.boolean(),
  reasoning: z.array(reasoningStepMetricSchema),
  tools: z.array(toolStepMetricSchema),
});
export type StepTelemetryResponse = z.output<typeof stepTelemetryResponseSchema>;

export const stepTelemetryRpc = defineRpc({
  name: "steps.telemetry",
  input: z.object({ agentId: z.string().min(1) }),
  output: stepTelemetryResponseSchema,
});

/**
 * Normalizes thought text into a short, whitespace-insensitive prefix key so
 * server-side transcript thoughts and client-side timeline reasoning items
 * match reliably regardless of line-ending or whitespace differences.
 */
export function normalizeThoughtKey(text: string | null | undefined): string {
  if (!text) return "";
  return text.replace(/\s+/g, " ").trim().slice(0, 120).toLowerCase();
}

/** Maps provider-specific tool names (e.g. AGY `run_command`) to broad families. */
export function normalizeToolFamily(name: string | null | undefined): string {
  const lower = (name ?? "").trim().toLowerCase();
  if (!lower) return "other";
  if (
    lower === "run_command" ||
    lower === "command_status" ||
    lower === "bash" ||
    lower === "shell" ||
    lower === "git" ||
    lower === "execute_command" ||
    lower === "exec"
  ) {
    return "shell";
  }
  if (lower === "read_file" || lower === "read" || lower === "view_file") return "read";
  if (lower === "edit_file" || lower === "edit" || lower === "replace_file_content" || lower === "multi_replace_file_content") {
    return "edit";
  }
  if (lower === "write_file" || lower === "write" || lower === "write_to_file") return "write";
  if (lower === "update_steps" || lower === "todo" || lower === "todowrite" || lower === "task_boundary") return "todo";
  if (
    lower === "search_web" ||
    lower === "web_search" ||
    lower === "grep" ||
    lower === "glob" ||
    lower === "find_by_name" ||
    lower === "grep_search" ||
    lower === "search"
  ) {
    return "search";
  }
  if (lower === "fetch" || lower === "web_fetch" || lower === "read_url_content") return "fetch";
  if (lower.startsWith("mcp_") || lower.startsWith("mcp__") || lower === "call_mcp_tool" || lower === "mcp") {
    return "mcp";
  }
  if (lower === "ask_question" || lower === "ask_user_question" || lower === "ask") return "ask";
  if (lower.includes("subagent") || lower === "task" || lower === "agent") return "agent";
  return lower;
}

/** Formats tokens/sec compactly for timeline row metadata (`194/s`, `8.4/s`). */
export function formatTps(tps: number | null | undefined): string | null {
  if (tps == null || !Number.isFinite(tps) || tps <= 0) return null;
  if (tps < 10) return `${tps.toFixed(1)}/s`;
  return `${Math.round(tps)}/s`;
}

/** Formats time-to-first-token compactly (`TTFT 420ms`, `TTFT 4.2s`, `TTFT 1m 05s`). */
export function formatTtft(ttftMs: number | null | undefined): string | null {
  if (ttftMs == null || !Number.isFinite(ttftMs) || ttftMs <= 0) return null;
  if (ttftMs < 1000) return `TTFT ${Math.round(ttftMs)}ms`;
  const seconds = ttftMs / 1000;
  if (seconds < 60) return `TTFT ${seconds.toFixed(1)}s`;
  const totalSeconds = Math.round(seconds);
  const minutes = Math.floor(totalSeconds / 60);
  const rest = totalSeconds % 60;
  return `TTFT ${minutes}m ${rest < 10 ? "0" : ""}${rest}s`;
}

/** Formats total tokens compactly (`850 tok`, `42.3K tok`, `128K tok`, `1.2M tok`). */
export function formatTokens(tokens: number | null | undefined): string | null {
  if (tokens == null || !Number.isFinite(tokens) || tokens <= 0) return null;
  if (tokens < 1_000) return `${Math.round(tokens)} tok`;
  if (tokens < 100_000) {
    const k = (tokens / 1_000).toFixed(1).replace(/\.0$/, "");
    return `${k}K tok`;
  }
  if (tokens < 1_000_000) return `${Math.round(tokens / 1_000)}K tok`;
  const m = (tokens / 1_000_000).toFixed(2).replace(/\.?0+$/, "");
  return `${m}M tok`;
}
