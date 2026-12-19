/**
 * Live tool-call duration observed on this client when the provider itself
 * omits `durationMs` on the timeline item.
 *
 * Mirrors `client/reasoning/observed.ts`: records the first timestamp seen
 * while `status === "running"`, and locks the elapsed span once the call
 * settles (`completed` / `failed` / `canceled`). Works across all providers
 * without requiring provider-specific disk logs.
 */

export const OBSERVED_TOOL_LIMIT = 4000;

interface ToolObservation {
  start: number;
  end: number | null;
}

const observations = new Map<string, ToolObservation>();

export function observeToolCall(
  key: string | null | undefined,
  running: boolean,
  at: number,
  now = Date.now(),
): void {
  if (!key) return;
  const ts = Number.isFinite(at) && at > 0 ? at : now;
  const existing = observations.get(key);
  if (existing) {
    if (!running && existing.end === null) {
      // Use host timestamp if it moved forward; otherwise use wall clock since mount.
      existing.end = ts > existing.start ? ts : Math.max(now, existing.start);
    }
    return;
  }
  if (!running) return;
  observations.set(key, { start: ts, end: null });
  while (observations.size > OBSERVED_TOOL_LIMIT) {
    const oldest = observations.keys().next().value as string;
    observations.delete(oldest);
  }
}

export function observedToolDurationMs(key: string | null | undefined): number | null {
  if (!key) return null;
  const record = observations.get(key);
  if (!record || record.end === null) return null;
  const span = record.end - record.start;
  return span > 0 ? span : null;
}

export function resetToolObservations(): void {
  observations.clear();
}
