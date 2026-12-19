import { beforeEach, describe, expect, it } from "vitest";
import {
  formatTps,
  normalizeThoughtKey,
  normalizeToolFamily,
  type StepTelemetryResponse,
} from "../../shared/step-telemetry-rpc";
import {
  combineStepTelemetry,
  conversationIdFromPersistence,
  isAntigravityProvider,
  resolveStepTps,
} from "../../server/step-telemetry";
import {
  matchReasoningTelemetry,
  matchToolTelemetry,
  resetStepTelemetryStore,
} from "../../client/state/step-telemetry";
import {
  observeToolCall,
  observedToolDurationMs,
  resetToolObservations,
} from "../../client/tools/observed";
import { reasoningHeaderText } from "../../client/reasoning/preview";
import { segmentReasoning } from "../../client/reasoning/segment";
import { summarizeTool } from "../../client/tools/summarize";
import { classifyTool } from "../../client/tools/classify";

describe("shared step telemetry helpers", () => {
  it("normalizes thought keys consistently across whitespace and case", () => {
    expect(normalizeThoughtKey("  Target   Implementation\n\tValidates  ")).toBe(
      "target implementation validates",
    );
    expect(normalizeThoughtKey("")).toBe("");
    expect(normalizeThoughtKey("a".repeat(200)).length).toBe(120);
  });

  it("maps provider tool names to common families", () => {
    expect(normalizeToolFamily("run_command")).toBe("shell");
    expect(normalizeToolFamily("read_file")).toBe("read");
    expect(normalizeToolFamily("edit_file")).toBe("edit");
    expect(normalizeToolFamily("write_file")).toBe("write");
    expect(normalizeToolFamily("update_steps")).toBe("todo");
    expect(normalizeToolFamily("mcp_github_get_issue")).toBe("mcp");
  });

  it("formats TPS values compactly", () => {
    expect(formatTps(null)).toBeNull();
    expect(formatTps(0)).toBeNull();
    expect(formatTps(194.6)).toBe("195/s");
    expect(formatTps(8.42)).toBe("8.4/s");
  });
});

describe("server step telemetry combining", () => {
  it("computes stream TPS when streaming duration is valid and falls back to whole duration otherwise", () => {
    const streamed = resolveStepTps({
      outputTokens: 600,
      ttftMs: 4000,
      streamingMs: 3000,
      durationMs: 7000,
    });
    expect(streamed.durationMs).toBe(7000);
    expect(streamed.tps).toBe(200);

    const shortFlush = resolveStepTps({
      outputTokens: 600,
      ttftMs: 9900,
      streamingMs: 100,
      durationMs: 10000,
    });
    expect(shortFlush.tps).toBe(60);
  });

  it("combines SQLite generation/step timings with transcript.jsonl steps", () => {
    const transcript = [
      JSON.stringify({
        step_index: 10,
        type: "PLANNER_RESPONSE",
        created_at: "2026-12-19T10:00:00Z",
        thinking: "Checking the repository layout before editing files.",
        output_tokens: 400,
        tool_calls: [
          { name: "read_file", args: { Path: "/workspace/src/app.ts" } },
          { name: "run_command", args: { CommandLine: "npm test" } },
        ],
      }),
      JSON.stringify({
        step_index: 11,
        type: "GENERIC",
        content: "Created At: 2026-12-19T10:00:05Z\nCompleted At: 2026-12-19T10:00:05Z\nfile content",
      }),
      JSON.stringify({
        step_index: 12,
        type: "GENERIC",
        content: "Created At: 2026-12-19T10:00:05Z\nCompleted At: 2026-12-19T10:00:07Z\nCommand exited with code 0.",
      }),
    ].join("\n");

    const times = new Map([
      [10, { createdMs: 1_000_000, viewableMs: 1_003_000, finishedMs: 1_005_000, completedMs: 1_005_000, startedMs: 1_005_000 }],
      [11, { createdMs: 1_005_010, viewableMs: 1_005_010, finishedMs: 1_005_010, completedMs: 1_005_095, startedMs: 1_005_015 }],
      [12, { createdMs: 1_005_020, viewableMs: 1_005_020, finishedMs: 1_005_020, completedMs: 1_007_120, startedMs: 1_005_020 }],
    ]);

    const res = combineStepTelemetry(
      {
        generations: [{ stepIndices: [10, 11, 12], outputTokens: 400, ttftMs: 3000, streamingMs: 2000 }],
        times,
      },
      transcript,
    );

    expect(res.available).toBe(true);
    expect(res.reasoning).toHaveLength(1);
    expect(res.reasoning[0]).toMatchObject({
      stepIndex: 10,
      durationMs: 5000,
      tps: 200,
      thoughtKey: "checking the repository layout before editing files.",
    });
    expect(res.tools).toHaveLength(2);
    expect(res.tools[0]).toMatchObject({ stepIndex: 11, family: "read", durationMs: 80 });
    expect(res.tools[1]).toMatchObject({ stepIndex: 12, family: "shell", durationMs: 2100 });
  });

  it("extracts conversation UUID from persistence payloads", () => {
    const uuid = "11111111-2222-3333-4444-555555555555";
    expect(conversationIdFromPersistence({ sessionId: uuid })).toBe(uuid);
    expect(
      conversationIdFromPersistence({ metadata: { pluginProviderPersistence: { data: { conversationId: uuid } } } }),
    ).toBe(uuid);
    expect(isAntigravityProvider("antigravity")).toBe(true);
    expect(isAntigravityProvider("claude")).toBe(false);
  });
});

describe("client step telemetry matching and rendering", () => {
  beforeEach(() => {
    resetToolObservations();
    resetStepTelemetryStore();
  });

  const snapshot: StepTelemetryResponse = {
    available: true,
    reasoning: [
      {
        stepIndex: 10,
        thoughtKey: normalizeThoughtKey("Inspecting the timeline code."),
        createdMs: 10_000,
        finishedMs: 14_000,
        durationMs: 4_000,
        ttftMs: 2_000,
        streamingMs: 2_000,
        outputTokens: 320,
        tps: 160,
      },
      {
        stepIndex: 20,
        thoughtKey: normalizeThoughtKey("Inspecting the timeline code."),
        createdMs: 50_000,
        finishedMs: 58_000,
        durationMs: 8_000,
        ttftMs: 4_000,
        streamingMs: 4_000,
        outputTokens: 800,
        tps: 200,
      },
    ],
    tools: [
      {
        stepIndex: 11,
        name: "read_file",
        family: "read",
        targetHint: "/workspace/src/app.ts",
        startedMs: 14_100,
        completedMs: 14_180,
        durationMs: 80,
      },
      {
        stepIndex: 12,
        name: "run_command",
        family: "shell",
        targetHint: "npm test",
        startedMs: 14_200,
        completedMs: 16_500,
        durationMs: 2_300,
      },
    ],
  };

  it("matches duplicate thought text using closest timestamp", () => {
    expect(matchReasoningTelemetry(snapshot, "Inspecting the timeline code.", 13_500)).toEqual({
      durationMs: 4_000,
      tps: 160,
    });
    expect(matchReasoningTelemetry(snapshot, "Inspecting the timeline code.", 57_000)).toEqual({
      durationMs: 8_000,
      tps: 200,
    });
  });

  it("matches tool duration by family, target hint, and timestamp", () => {
    const readView = classifyTool({
      name: "read_file",
      status: "completed",
      detail: { type: "read", filePath: "/workspace/src/app.ts" },
    });
    expect(matchToolTelemetry(snapshot, readView, 14_150)).toBe(80);

    const shellView = classifyTool({
      name: "run_command",
      status: "completed",
      detail: { type: "shell", command: "npm test" },
    });
    expect(matchToolTelemetry(snapshot, shellView, 16_400)).toBe(2_300);
  });

  it("tracks live observed tool duration across running -> completed", () => {
    observeToolCall("agent:call-1", true, 1_000, 1_000);
    expect(observedToolDurationMs("agent:call-1")).toBeNull();
    observeToolCall("agent:call-1", false, 2_450, 2_450);
    expect(observedToolDurationMs("agent:call-1")).toBe(1_450);
  });

  it("renders duration and TPS in reasoning header meta", () => {
    const prose = segmentReasoning("Checking the timeline renderer.");
    expect(reasoningHeaderText(prose, false, 12_300, 194.2)).toEqual({
      verb: "Thought",
      preview: "Checking the timeline renderer.",
      meta: ["12s", "194/s"],
    });
    expect(reasoningHeaderText(prose, true, 12_300, 194.2).meta).toEqual([]);
  });

  it("renders duration in Read tool summary meta when present", () => {
    const view = {
      ...classifyTool({
        name: "read_file",
        status: "completed",
        detail: { type: "read", filePath: "/workspace/src/app.ts", offset: 1, limit: 120 },
      }),
      durationMs: 85,
    };
    expect(summarizeTool(view).meta).toEqual(["L1–120", "85ms"]);
  });
});
