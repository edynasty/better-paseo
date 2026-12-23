import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { beforeEach, describe, expect, it } from "vitest";
import {
  formatTokens,
  formatTps,
  formatTtft,
  normalizeThoughtKey,
  normalizeToolFamily,
  type StepTelemetryResponse,
} from "../../shared/step-telemetry-rpc";
import { toolbarLabel } from "../../client/i18n/toolbar-strings";
import {
  combineStepTelemetry,
  conversationIdFromPersistence,
  isAntigravityProvider,
  parseAgyModelAndEffort,
  resolveStepTps,
} from "../../server/step-telemetry";
import {
  extractPersistenceIds,
  isSupportedTelemetryProvider,
  locateOmpPiSubagentFile,
  parseClaudeStepTelemetry,
  parseCodexRolloutTelemetry,
  parseCodexThreadItems,
  parseDevinStepTelemetry,
  parseOmpPiStepTelemetry,
  parseOpenCodeStepTelemetry,
  parseProviderSubagentAgentId,
} from "../../server/step-telemetry-providers";
import { summarizeToolGroup } from "../../client/tools/group";
import {
  matchReasoningTelemetry,
  matchReplyModelTelemetry,
  matchToolTelemetry,
  resetStepTelemetryStore,
} from "../../client/state/step-telemetry";
import { registerTimelineEntry, replyEndsTurn } from "../../client/timeline-order";
import {
  observeToolCall,
  observedToolDurationMs,
  resetToolObservations,
} from "../../client/tools/observed";
import { reasoningHeaderText, splitCompactReasoningMeta } from "../../client/reasoning/preview";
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

  it("formats TPS, TTFT, and total tokens compactly in English", () => {
    expect(formatTps(null)).toBeNull();
    expect(formatTps(0)).toBeNull();
    expect(formatTps(194.6)).toBe("195/s");
    expect(formatTps(8.42)).toBe("8.4/s");
    expect(formatTtft(null)).toBeNull();
    expect(formatTtft(0)).toBeNull();
    expect(formatTtft(420)).toBe("TTFT 420ms");
    expect(formatTtft(4210)).toBe("TTFT 4.2s");
    expect(formatTtft(65_000)).toBe("TTFT 1m 05s");
    expect(formatTokens(null)).toBeNull();
    expect(formatTokens(0)).toBeNull();
    expect(formatTokens(850)).toBe("850");
    expect(formatTokens(42_340)).toBe("42.3K");
    expect(formatTokens(128_400)).toBe("128K");
    expect(formatTokens(1_250_000)).toBe("1.25M");
    expect(toolbarLabel("TTFT 4.2s", "zh")).toBe("TTFT 4.2s");
    expect(toolbarLabel("TTFT 4.2s", "en")).toBe("TTFT 4.2s");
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
        totalTokens: 24_500,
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
        totalTokens: 51_200,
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
      ttftMs: 2_000,
      tps: 160,
      outputTokens: 320,
    });
    expect(matchReasoningTelemetry(snapshot, "Inspecting the timeline code.", 57_000)).toEqual({
      durationMs: 8_000,
      ttftMs: 4_000,
      tps: 200,
      outputTokens: 800,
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

  it("renders duration, TTFT, TPS, and output tokens separated by | in reasoning header meta", () => {
    const prose = segmentReasoning("Checking the timeline renderer.");
    expect(reasoningHeaderText(prose, false, 12_300, 194.2, 4_210, 1_484)).toEqual({
      verb: "Thought",
      preview: "Checking the timeline renderer.",
      meta: ["12s | TTFT 4.2s | 194/s | 1.5K"],
    });
    expect(reasoningHeaderText(prose, true, 12_300, 194.2, 4_210, 1_484).meta).toEqual([]);

    const singleSection = segmentReasoning("**Inspecting telemetry**\n\nChecking files.");
    expect(reasoningHeaderText(singleSection, false, 7_732, 191.5, 6_249, 284)).toEqual({
      verb: "Thought",
      preview: "Inspecting telemetry",
      meta: ["8s | TTFT 6.2s | 192/s | 284"],
    });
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

  it("matches tools deterministically by exact callId even with distant timestamps", () => {
    const withIds: StepTelemetryResponse = {
      available: true,
      reasoning: [],
      tools: [
        {
          stepIndex: 0,
          callId: "call_alpha",
          name: "exec",
          family: "shell",
          targetHint: "",
          startedMs: 1_000,
          completedMs: 1_045,
          durationMs: 45,
        },
        {
          stepIndex: 1,
          callId: "call_beta",
          name: "exec",
          family: "shell",
          targetHint: "",
          startedMs: 1_000,
          completedMs: 3_500,
          durationMs: 2_500,
        },
      ],
    };
    const shellView = classifyTool({
      name: "exec",
      status: "completed",
      detail: { type: "shell", command: "ls" },
    });
    expect(matchToolTelemetry(withIds, shellView, 999_999, "call_beta")).toBe(2_500);
    expect(matchToolTelemetry(withIds, shellView, 999_999, "call_alpha")).toBe(45);
  });

  it("sums durations on grouped tool rows", () => {
    const a = {
      ...classifyTool({ name: "read", status: "completed", detail: { type: "read", filePath: "/workspace/a.ts" } }),
      durationMs: 120,
    };
    const b = {
      ...classifyTool({ name: "read", status: "completed", detail: { type: "read", filePath: "/workspace/a.ts" } }),
      durationMs: 280,
    };
    expect(summarizeToolGroup([a, b]).meta).toContain("400ms");
  });
});

describe("multi-provider step telemetry parsers", () => {
  it("recognizes all supported providers and unwraps persistence IDs", () => {
    for (const p of ["antigravity", "omp", "pi", "devin", "devin-acp", "codex", "claude", "opencode"]) {
      expect(isSupportedTelemetryProvider(p)).toBe(true);
    }
    expect(isSupportedTelemetryProvider("unknown-provider")).toBe(false);
    expect(
      extractPersistenceIds({
        sessionId: 'plugin:{"version":1,"data":{"sessionId":"sweet-antelope"}}',
      }),
    ).toEqual({ sessionId: "sweet-antelope", nativeHandle: null });
    expect(
      extractPersistenceIds({
        sessionId: "01a279f8-c263-7194-9685-612e2b04ba80",
        nativeHandle: "/workspace/.omp/agent/sessions/proj/session.jsonl",
      }),
    ).toEqual({
      sessionId: "01a279f8-c263-7194-9685-612e2b04ba80",
      nativeHandle: "/workspace/.omp/agent/sessions/proj/session.jsonl",
    });
  });

  it("parses OMP/Pi JSONL reasoning TPS and tool durations by callId", () => {
    const jsonl = [
      JSON.stringify({
        type: "message",
        timestamp: "2026-12-19T09:44:19.280Z",
        message: {
          role: "assistant",
          timestamp: 10_000,
          completedAt: 17_732,
          duration: 7_732,
          ttft: 6_250,
          usage: { output: 284, reasoningTokens: 215 },
          content: [
            { type: "thinking", thinking: "**Analyzing repo**\nChecking files." },
            { type: "toolCall", id: "call_1", name: "glob", arguments: { pattern: "*.ts" } },
            { type: "toolCall", id: "call_2", name: "grep", arguments: { pattern: "foo" } },
          ],
        },
      }),
      JSON.stringify({
        type: "message",
        timestamp: "2026-12-19T09:44:19.308Z",
        message: { role: "toolResult", toolCallId: "call_1", toolName: "glob", timestamp: 17_760 },
      }),
      JSON.stringify({
        type: "message",
        timestamp: "2026-12-19T09:44:19.378Z",
        message: { role: "toolResult", toolCallId: "call_2", toolName: "grep", timestamp: 17_829 },
      }),
    ].join("\n");

    const res = parseOmpPiStepTelemetry(jsonl);
    expect(res.reasoning).toHaveLength(1);
    expect(res.reasoning[0]).toMatchObject({
      durationMs: 7_732,
      ttftMs: 6_250,
      streamingMs: 1_482,
      outputTokens: 284,
      thoughtKey: normalizeThoughtKey("**Analyzing repo**\nChecking files."),
    });
    expect(res.reasoning[0]!.tps).toBeCloseTo(284 / 1.482, 1);
    expect(res.tools).toEqual([
      expect.objectContaining({ callId: "call_1", family: "search", durationMs: 28 }),
      expect.objectContaining({ callId: "call_2", family: "search", durationMs: 97 }),
    ]);
  });

  it("parses Devin sessions.db message_nodes with deduplicated assistant metrics and chisel tool timing", () => {
    const nodes = [
      {
        node_id: 1,
        created_at: 1_797_664_483,
        chat_message: JSON.stringify({
          message_id: "msg-1",
          role: "assistant",
          thinking: { thinking: "Checking AGENTS.md before editing." },
          metadata: {
            started_generation_at: "2026-12-19T07:14:36.000Z",
            created_at: "2026-12-19T07:14:43.150Z",
            metrics: { ttft_ms: 4200, total_time_ms: 7150, output_tokens: 506, tokens_per_sec: 172.0 },
          },
        }),
      },
      {
        node_id: 2,
        created_at: 1_797_664_486,
        chat_message: JSON.stringify({
          message_id: "msg-1",
          role: "assistant",
          metadata: {
            created_at: "2026-12-19T07:14:43.150Z",
            metrics: { total_time_ms: 7150, output_tokens: 506, tokens_per_sec: 172.0 },
          },
        }),
      },
      {
        node_id: 3,
        created_at: 1_797_664_486,
        chat_message: JSON.stringify({
          role: "tool",
          tool_call_id: "call_devin_1",
          metadata: {
            telemetry: { operation: "exec" },
            extensions: {
              "chisel/tool_call_timing": {
                started_at: "2026-12-19T07:14:43.800Z",
                finished_at: "2026-12-19T07:14:43.839Z",
                duration_ms: 39,
              },
            },
          },
        }),
      },
    ];
    const res = parseDevinStepTelemetry(nodes, []);
    expect(res.reasoning).toHaveLength(1);
    expect(res.reasoning[0]).toMatchObject({
      durationMs: 7150,
      tps: 172,
      thoughtKey: "checking agents.md before editing.",
    });
    expect(res.tools).toHaveLength(1);
    expect(res.tools[0]).toMatchObject({
      callId: "call_devin_1",
      family: "shell",
      durationMs: 39,
    });
  });

  it("parses Codex thread_items and merges rollout token_count TPS", () => {
    const rollout = [
      JSON.stringify({
        type: "event_msg",
        timestamp: "2026-12-19T10:00:08.500Z",
        payload: { type: "token_count", info: { last_token_usage: { output_tokens: 400 } } },
      }),
    ].join("\n");
    const { tokens } = parseCodexRolloutTelemetry(rollout);
    const t0 = Date.parse("2026-12-19T10:00:00.000Z");
    const res = parseCodexThreadItems(
      [
        {
          item_id: "rs_1",
          item_type: "reasoning",
          created_at_ms: t0,
          started_at_ms: t0,
          completed_at_ms: t0 + 8_000,
          item_json: JSON.stringify({ summary: ["**Inspecting tests**"] }),
        },
        {
          item_id: "exec-1",
          item_type: "commandExecution",
          created_at_ms: t0 + 8_100,
          started_at_ms: t0 + 8_100,
          completed_at_ms: t0 + 9_724,
          item_json: JSON.stringify({ command: "npm test" }),
        },
      ],
      tokens,
    );
    expect(res.reasoning[0]).toMatchObject({
      durationMs: 8_000,
      outputTokens: 400,
      tps: 50,
      thoughtKey: "**inspecting tests**",
    });
    expect(res.tools[0]).toMatchObject({
      callId: "exec-1",
      family: "shell",
      durationMs: 1_624,
    });
  });

  it("parses Claude Code JSONL assistant thinking TPS and tool_result duration", () => {
    const jsonl = [
      JSON.stringify({
        type: "user",
        timestamp: "2026-12-19T10:00:00.000Z",
        message: { role: "user", content: "Check the file" },
      }),
      JSON.stringify({
        type: "assistant",
        timestamp: "2026-12-19T10:00:02.000Z",
        message: {
          id: "msg_claude_1",
          model: "claude-sonnet-4-5",
          usage: { output_tokens: 120 },
          content: [{ type: "thinking", thinking: "Need to read package.json first." }],
        },
      }),
      JSON.stringify({
        type: "assistant",
        timestamp: "2026-12-19T10:00:04.000Z",
        message: {
          id: "msg_claude_1",
          model: "claude-sonnet-4-5",
          usage: { output_tokens: 300 },
          content: [{ type: "tool_use", id: "toolu_1", name: "Read", input: { file_path: "/workspace/package.json" } }],
        },
      }),
      JSON.stringify({
        type: "user",
        timestamp: "2026-12-19T10:00:04.140Z",
        toolUseResult: { durationMs: 135 },
        message: {
          role: "user",
          content: [{ type: "tool_result", tool_use_id: "toolu_1", content: "{}" }],
        },
      }),
    ].join("\n");

    const res = parseClaudeStepTelemetry(jsonl);
    expect(res.reasoning).toHaveLength(1);
    expect(res.reasoning[0]).toMatchObject({
      durationMs: 4_000,
      ttftMs: 2_000,
      streamingMs: 2_000,
      outputTokens: 300,
      tps: 150,
      thoughtKey: "need to read package.json first.",
    });
    expect(res.tools).toHaveLength(1);
    expect(res.tools[0]).toMatchObject({
      callId: "toolu_1",
      family: "read",
      durationMs: 135,
    });
  });

  it("parses OpenCode SQLite message/part reasoning and tool metrics", () => {
    const res = parseOpenCodeStepTelemetry(
      [
        {
          id: "msg_1",
          time_created: 10_000,
          time_updated: 15_000,
          data: JSON.stringify({ role: "assistant", tokens: { output: 200, reasoning: 300 } }),
        },
      ],
      [
        {
          id: "prt_1",
          message_id: "msg_1",
          time_created: 10_000,
          time_updated: 14_000,
          data: JSON.stringify({
            type: "reasoning",
            text: "Planning the OpenCode refactor.",
            time: { start: 10_000, end: 14_000 },
          }),
        },
        {
          id: "prt_2",
          message_id: "msg_1",
          time_created: 14_100,
          time_updated: 14_850,
          data: JSON.stringify({
            type: "tool",
            callID: "oc_call_1",
            tool: "bash",
            state: { input: { command: "git status" }, time: { start: 14_100, end: 14_850 } },
          }),
        },
      ],
    );
    expect(res.reasoning[0]).toMatchObject({
      durationMs: 4_000,
      outputTokens: 500,
      tps: 100,
      thoughtKey: "planning the opencode refactor.",
    });
    expect(res.tools[0]).toMatchObject({
      callId: "oc_call_1",
      family: "shell",
      durationMs: 750,
    });
  });

  it("parses Paseo virtual provider subagent agentIds", () => {
    expect(parseProviderSubagentAgentId("provider:parent-123:RuntimeInventory")).toEqual({
      parentAgentId: "parent-123",
      subagentId: "RuntimeInventory",
    });
    expect(parseProviderSubagentAgentId("provider:parent%3A1:Nested.Sub%202")).toEqual({
      parentAgentId: "parent:1",
      subagentId: "Nested.Sub 2",
    });
    expect(parseProviderSubagentAgentId("3c00f381-31fe-4710-80fa-ef323b704d9b")).toBeNull();
    expect(parseProviderSubagentAgentId("provider:only-parent:")).toBeNull();
    expect(parseProviderSubagentAgentId("provider:a:b:c")).toBeNull();
  });

  it("locates direct, nested, and ancestor-forked OMP subagent JSONL files safely", () => {
    const root = mkdtempSync(join(tmpdir(), "bp-omp-sub-"));
    try {
      const projDir = join(root, "agent", "sessions", "-workspace-demo");
      const origBase = join(projDir, "2026-12-19T07-00-00-000Z_orig-id");
      const forkBase = join(projDir, "2026-12-19T08-00-00-000Z_fork-id");
      mkdirSync(join(origBase, "ParentSub"), { recursive: true });
      mkdirSync(forkBase, { recursive: true });

      const origFile = `${origBase}.jsonl`;
      const forkFile = `${forkBase}.jsonl`;
      writeFileSync(origFile, `${JSON.stringify({ type: "session", id: "orig-id" })}\n`);
      writeFileSync(
        forkFile,
        `${JSON.stringify({ type: "session", id: "fork-id", parentSession: origFile })}\n`,
      );

      const directSub = join(forkBase, "RuntimeInventory.jsonl");
      const nestedSub = join(origBase, "ParentSub", "ParentSub.ChildSub.jsonl");
      const ancestorSub = join(origBase, "EarlierTask.jsonl");
      writeFileSync(directSub, "");
      writeFileSync(nestedSub, "");
      writeFileSync(ancestorSub, "");

      expect(locateOmpPiSubagentFile(forkFile, "RuntimeInventory", [root])).toBe(directSub);
      expect(locateOmpPiSubagentFile(forkFile, "ParentSub.ChildSub", [root])).toBe(nestedSub);
      expect(locateOmpPiSubagentFile(forkFile, "EarlierTask", [root])).toBe(ancestorSub);
      expect(locateOmpPiSubagentFile(forkFile, "../escape", [root])).toBeNull();
      expect(locateOmpPiSubagentFile(forkFile, "a/b", [root])).toBeNull();
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it("moves multi-part reasoning telemetry to subMeta on compact (mobile) rows only", () => {
    const telemetry = "25s | TTFT 2.1s | 105/s | 1.5K";
    expect(splitCompactReasoningMeta([telemetry], false)).toEqual({
      meta: [telemetry],
      subMeta: [],
    });
    expect(splitCompactReasoningMeta([telemetry], true)).toEqual({
      meta: [],
      subMeta: [telemetry],
    });
    expect(splitCompactReasoningMeta(["3 步", telemetry], true)).toEqual({
      meta: ["3 步"],
      subMeta: [telemetry],
    });
    expect(splitCompactReasoningMeta(["8s"], true)).toEqual({
      meta: ["8s"],
      subMeta: [],
    });
  });

  it("extracts AGY model labels and effort without stripping non-effort parentheticals", () => {
    expect(parseAgyModelAndEffort("gemini-4-neon", "Gemini Neon (High)")).toEqual({
      model: "gemini-4-neon",
      modelLabel: "Gemini Neon",
      thinkingOptionId: "high",
    });
    expect(parseAgyModelAndEffort("gemini-4-hydrogen-tiered-high", "Gemini Hydrogen (High)")).toEqual({
      model: "gemini-4-hydrogen-tiered-high",
      modelLabel: "Gemini Hydrogen",
      thinkingOptionId: "high",
    });
    expect(parseAgyModelAndEffort("gemini-pro-orchestrator-neon", "Orchestrator (Neon)")).toEqual({
      model: "gemini-pro-orchestrator-neon",
      modelLabel: "Orchestrator (Neon)",
    });
    expect(parseAgyModelAndEffort("gemini-4-neon-xhigh")).toEqual({
      model: "gemini-4-neon-xhigh",
      thinkingOptionId: "xhigh",
    });
  });

  it("populates models in AGY combineStepTelemetry from DB generations and transcript rows", () => {
    const t0 = Date.parse("2026-12-23T08:00:00.000Z");
    const t1 = Date.parse("2026-12-23T08:00:10.000Z");
    const transcript = [
      JSON.stringify({
        step_index: 1,
        type: "PLANNER_RESPONSE",
        created_at: new Date(t0).toISOString(),
        thinking: "Checking code",
      }),
      JSON.stringify({
        step_index: 3,
        type: "PLANNER_RESPONSE",
        created_at: new Date(t1).toISOString(),
        model: "gemini-4-hydrogen-tiered-high",
      }),
    ].join("\n");
    const res = combineStepTelemetry(
      {
        generations: [
          {
            stepIndices: [1],
            outputTokens: 100,
            ttftMs: 1000,
            streamingMs: 2000,
            model: "gemini-4-neon",
            displayName: "Gemini Neon (High)",
          },
          {
            stepIndices: [5],
            outputTokens: 50,
            ttftMs: 500,
            streamingMs: 1000,
            model: "gemini-pro-orchestrator-neon",
            displayName: "Orchestrator (Neon)",
          },
        ],
        times: new Map([
          [1, { createdMs: t0, viewableMs: null, finishedMs: t0 + 3000, completedMs: null, startedMs: null }],
          [5, { createdMs: t1 + 5000, viewableMs: null, finishedMs: t1 + 6500, completedMs: null, startedMs: null }],
        ]),
      },
      transcript,
    );
    expect(res.models).toEqual([
      { at: t0 + 3000, model: "gemini-4-neon", modelLabel: "Gemini Neon", thinkingOptionId: "high" },
      { at: t1, model: "gemini-4-hydrogen-tiered-high", thinkingOptionId: "high" },
      { at: t1 + 6500, model: "gemini-pro-orchestrator-neon", modelLabel: "Orchestrator (Neon)" },
    ]);
  });

  it("extracts models across OMP, Claude, Codex, and OpenCode parsers", () => {
    const ompRes = parseOmpPiStepTelemetry([
      JSON.stringify({ type: "model_change", model: "anthropic/claude-opus-5-5" }),
      JSON.stringify({ type: "thinking_level_change", thinkingLevel: "max" }),
      JSON.stringify({
        type: "message",
        timestamp: "2026-12-23T08:00:05.000Z",
        message: { role: "assistant", duration: 2000, ttft: 500, usage: { output: 200 } },
      }),
    ].join("\n"));
    expect(ompRes.models).toEqual([
      { at: Date.parse("2026-12-23T08:00:05.000Z"), model: "anthropic/claude-opus-5-5", thinkingOptionId: "max" },
    ]);

    const claudeRes = parseClaudeStepTelemetry([
      JSON.stringify({
        type: "assistant",
        timestamp: "2026-12-23T08:01:00.000Z",
        effort: "high",
        message: { id: "msg_1", role: "assistant", model: "claude-sonnet-5-5", usage: { output_tokens: 120 }, content: [] },
      }),
    ].join("\n"));
    expect(claudeRes.models).toEqual([
      { at: Date.parse("2026-12-23T08:01:00.000Z"), model: "claude-sonnet-5-5", thinkingOptionId: "high" },
    ]);

    const codexRes = parseCodexRolloutTelemetry([
      JSON.stringify({ type: "turn_context", timestamp: "2026-12-23T08:02:00.000Z", payload: { model: "gpt-6.1-sol", effort: "high" } }),
      JSON.stringify({ type: "response_item", timestamp: "2026-12-23T08:02:05.000Z", payload: { type: "message", role: "assistant" } }),
    ].join("\n"));
    expect(codexRes.models).toEqual([
      { at: Date.parse("2026-12-23T08:02:05.000Z"), model: "gpt-6.1-sol", thinkingOptionId: "high" },
    ]);

    const opencodeRes = parseOpenCodeStepTelemetry([
      {
        id: "oc_m1",
        time_created: 1_700_000_000_000,
        time_updated: 1_700_000_005_000,
        data: JSON.stringify({ role: "assistant", providerID: "google", modelID: "gemini-4-neon", variant: "high", tokens: { output: 80 } }),
      },
    ], []);
    expect(opencodeRes.models).toEqual([
      { at: 1_700_000_005_000, model: "google/gemini-4-neon", thinkingOptionId: "high" },
    ]);
  });

  it("matches reply model telemetry across mid-session model switches and fallbacks", () => {
    const snapshot: StepTelemetryResponse = {
      available: true,
      provider: "antigravity",
      reasoning: [],
      tools: [],
      models: [
        { at: 10_000, model: "gemini-4-neon", modelLabel: "Gemini Neon", thinkingOptionId: "high" },
        { at: 50_000, model: "gemini-4-hydrogen-tiered-high", modelLabel: "Gemini Hydrogen", thinkingOptionId: "high" },
      ],
    };
    expect(matchReplyModelTelemetry(snapshot, 12_000)).toEqual({
      provider: "antigravity",
      model: "gemini-4-neon",
      modelLabel: "Gemini Neon",
      thinkingOptionId: "high",
    });
    expect(matchReplyModelTelemetry(snapshot, 60_000)).toEqual({
      provider: "antigravity",
      model: "gemini-4-hydrogen-tiered-high",
      modelLabel: "Gemini Hydrogen",
      thinkingOptionId: "high",
    });
    expect(matchReplyModelTelemetry(snapshot, 1_000)).toEqual({
      provider: "antigravity",
      model: "gemini-4-neon",
      modelLabel: "Gemini Neon",
      thinkingOptionId: "high",
    });
    expect(matchReplyModelTelemetry({ available: true, provider: "antigravity", reasoning: [], tools: [], models: [{ at: 0, model: "fallback-model" }] }, 12_000)).toEqual({
      provider: "antigravity",
      model: "fallback-model",
      modelLabel: null,
      thinkingOptionId: undefined,
    });
  });

  it("detects subagent reply turn boundaries accurately via replyEndsTurn", () => {
    const id = "provider:parent-turn-test:sub-1";
    const cleanups = [
      registerTimelineEntry(id, 1000, "prompt", "p1"),
      registerTimelineEntry(id, 2000, "reply", "r1"),
      registerTimelineEntry(id, 3000, "tool", "t1"),
      registerTimelineEntry(id, 4000, "reply", "r2"),
      registerTimelineEntry(id, 5000, "prompt", "p2"),
      registerTimelineEntry(id, 6000, "reply", "r3"),
    ];
    try {
      expect(replyEndsTurn(id, 2000, "reply")).toBe(false); // followed by tool
      expect(replyEndsTurn(id, 4000, "reply")).toBe(true); // followed by prompt
      expect(replyEndsTurn(id, 6000, "reply")).toBe(true); // tail of timeline
    } finally {
      for (const cleanup of cleanups) cleanup();
    }
  });
});
