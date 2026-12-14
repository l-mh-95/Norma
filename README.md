# Norma

A general-purpose **Agent Harness SDK in Go**. Norma is the engine that turns a language model into an autonomous agent: a streaming tool-use loop that lets a model read, run, and reason its way through a task while you keep control of the prompt, the tools, and the safety boundary.

You point it at any model (via the **Anthropic** *or* **OpenAI** wire format), drive it with a **host-controlled system prompt**, and extend it with your own tools, permission policy, hooks, and subagents. It ships as a focused, near-dependency-free library — the loop, scheduler, and safety boundary are provider- and scenario-agnostic: they don't know whether they're driving a coding agent, a security auditor, or a customer-support bot.

**What you get out of the box:** dual-format streaming, a fail-closed tool system with the standard file/shell toolset, a four-stage permission pipeline, automatic context-window management, lifecycle hooks, subagents, MCP, plan mode, long-term memory, a skill system, background tasks, and multi-agent coordination — all behind one stateful `Session`.

Module path: `github.com/Autumn-27/norma` · Go 1.23+ (uses `iter`).

## Packages

| Package | Responsibility |
|---|---|
| `llm` | Vendor-neutral message model (`Message`/`ContentBlock`/`StreamEvent`) + `Provider` interface. `NewProvider(Config{Format})` builds an **Anthropic**, **OpenAI** or **OpenAI Responses** adapter; all stream and support tool calls, normalized to one event type. Image blocks are carried in the same model and translated per wire format; `Config.Vision` declares a model that accepts them. |
| `tool` | `CoreTool` contract, fail-closed `Build` factory, `Registry`, a lightweight JSON-Schema validator, and the core tools: **Read, Write, Edit, MultiEdit, LS, Glob, Grep, Bash** (default set) plus opt-in **WebFetch** / **WebSearch** (network, permission-gated), **TodoWrite** (stateful planning), **AskUserQuestion** (structured mid-task questions), background-task tools (**TaskOutput/TaskStop/TaskList/Monitor**), and **deferred tools** — schemas withheld from the model to save context, discovered on demand via `SearchExtraTools` and invoked through `ExecuteExtraTool`. Read returns PNG/JPEG/GIF/WebP files as image content for a vision model (downscaling and EXIF-orienting them as needed). |
| `permission` | The safety boundary: `allow`/`deny`/`ask` decisions, six `PermissionMode`s, allow/deny rules with deny-priority, and the four-stage `Evaluate` pipeline. |
| `harness` | The loop: `Query` streams `Event`s (`iter.Seq2`), schedules tools (parallel for read-only, serial for mutating), pairs every `tool_use` with a `tool_result` (synthetic on deny/abort), enforces termination reasons, and threads cancellation. `QueryDeps` injects side effects for testing. |
| `compaction` | Context-window management: Snip / MicroCompact / Context Collapse / AutoCompact, a circuit breaker, reactive recovery from prompt-too-long, and non-destructive `compact_boundary` summaries. Invoked skills are re-injected verbatim after each boundary so their instructions survive summarization. |
| `hook` | Eight lifecycle hooks (PreToolUse, PostToolUse, Stop, …) as Go callbacks that can block, rewrite input, inject context, or gate the Stop transition. |
| `subagent` | An `Agent` tool that delegates to isolated child agents reusing the same loop, with a recursion-depth guard. |
| `mcp` | Model Context Protocol integration: a stdio JSON-RPC client and in-process servers, exposing tools as `mcp__<server>__<tool>`. |
| `plan` | Plan mode: read-only exploration → `ExitPlanMode` presents a plan for approval → the permission mode flips mid-loop so the agent can implement. |
| `memory` | Persistent long-term memory: markdown-with-frontmatter files + a `MEMORY.md` index, relevance selection, staleness warnings, and `RecallMemory`/`RecordMemory` tools. |
| `skill` | Named, reusable instruction packages loaded from `SKILL.md` files (YAML frontmatter — `name`/`description`/`license`/`compatibility`/`mcps` — plus a Markdown body). A `Skill` tool injects a chosen skill's procedure on demand as standing guidance that survives compaction, and can unlock a skill's declared MCP tools on invocation. |
| `coordinator` | Coordinator mode: a top-level agent that decomposes work and delegates to isolated `worker` subagents — LLM-driven (Agent tool + system segment) or programmatic (`RunParallel` fan-out). |
| `agentcore` | The public entry point: a stateful `Session` whose `Prompt` streams the loop, plus a one-shot `Run`. Aggregates everything above, and optionally persists an append-only JSONL transcript so a session can be resumed (`Session.Resume`). |

## Quick start

```go
prov, _ := llm.NewProvider(llm.Config{Format: llm.FormatAnthropic, Model: "your-model-name", Vision: true})
// or:  llm.Config{Format: llm.FormatOpenAI, BaseURL: "https://api.deepseek.com/v1", Model: "deepseek-chat"}

sess := agentcore.NewSession(agentcore.Options{
    Provider:       prov,
    SystemPrompt:   []string{"You are a helpful coding agent."}, // the SDK injects NO preset prompt
    PermissionMode: permission.ModeDefault,
    CanUseTool:     myApprovalCallback, // gates mutating tools
})

for ev, err := range sess.Prompt(ctx, "Add a /health endpoint and run the tests.") {
    if err != nil { /* ... */ }
    if ev.Kind == harness.KindText { fmt.Print(ev.Text) }
}

// Images: attach one to the prompt, or let the agent Read it itself.
img, _ := tool.ImageBlockFromFile("screen.png")
for ev, err := range sess.Prompt(ctx, "What is wrong with this layout?", img) {
    if err != nil { /* ... */ }
    if ev.Kind == harness.KindText { fmt.Print(ev.Text) }
}
```

## CLI demo

```bash
go build -o agentcore ./cmd/agentcore

ANTHROPIC_API_KEY=... ./agentcore -provider anthropic -model your-model-name
OPENAI_API_KEY=...    ./agentcore -provider openai    -model gpt-4o
./agentcore -provider openai -model gpt-4o -yes -p "summarize the go files here"
```

Mutating tools (Write/Edit/Bash) prompt for approval unless `-yes` is set. Supply your own system prompt with `-system FILE`.

## Design highlights

- **Dual wire formats, one model.** Both adapters translate to/from a single Anthropic-style content-block model, so the loop and tools never change when you switch providers. Reasoning models' `reasoning_content` surfaces as thinking events.
- **Multimodal, behind one flag.** `llm.Config.Vision` is the only switch: it lets Read return image content and keeps image payloads on the wire. Without it, images are projected to a stable placeholder at the provider boundary instead of failing the request. Images ride the neutral content-block model and are encoded natively per format (Anthropic `image`, OpenAI `image_url`/`input_image`), including inside tool results.
- **Host owns the prompt.** The SDK ships no preset system prompt — `Options.SystemPrompt` is yours. Coding / security-audit prompts live in `examples/`, not the core.
- **Fail-closed tools.** New tools default to not-read-only, not-concurrency-safe, approval-required. Read-only tools opt in and become eligible for parallel execution.
- **`iter.Seq2` streaming.** `Prompt` and `Query` are range-over-func iterators; cancellation is via `context.Context`.

## Examples

- `examples/custom-llm` — three provider configs + a custom non-coding prompt + a custom tool.
- `examples/coding-agent` — full coding agent with interactive permissions, a PreToolUse hook, and compaction.
- `examples/security-audit` — read-only auditor that delegates to a subagent.
- `examples/planner-memory` — plan mode (explore → approve → implement) plus persistent memory.
- `examples/vision` — attaching an image to a prompt and letting the agent read image files itself.

## Tests

```bash
go test ./...
```

Coverage: both provider adapters over `httptest` SSE; the loop end-to-end with a scripted provider (tool execution, message threading, permission denial, max-turns, parallel reads); real tool execution in a temp dir; the permission pipeline matrix; compaction (auto-summary, circuit breaker, micro-compact); hooks (block/rewrite/Stop-gating); subagent dispatch + depth guard; and the MCP client over in-memory pipes.

## Multimodal (vision)

Two paths reach a vision model, and both end in the same neutral image block:

- **Host attachment** — `tool.ImageBlockFromFile(path)` then `sess.Prompt(ctx, text, img)`.
- **Agent read** — the `Read` tool returns image content for PNG/JPEG/GIF/WebP files, detected by file signature (a renamed or extension-less image still works).

Behaviour worth knowing:

- **`llm.Config.Vision` is required and fail-closed.** Neither wire format can report vision support, and a text-only model rejects image content on every turn. Undeclared: Read answers with an attributable error, and images anywhere in the history become a placeholder (`[image omitted …]`) at the provider boundary — so a transcript recorded against a vision model can be resumed on a text-only one.
- **Per-format encoding is automatic.** Anthropic takes `image` blocks (including inside `tool_result`); the Responses API takes `input_image` parts (including in `function_call_output`); Chat Completions can only put images on user messages, so a tool-produced image is lifted into the user turn that follows the tool results, with a marker in the tool text.
- **Images are bounded locally.** Anything beyond a 1568px long edge / ~1.15MP is downscaled with a box filter, EXIF orientation is applied (phone photos arrive upright), and the encoded result is held to 5 MiB (Anthropic's per-image limit). Undersized images are forwarded byte-for-byte; WebP is forwarded but cannot be downscaled (no decoder in the standard library).
- **Requests have an image budget.** `llm.Config.MaxRequestImageBytes` (default 20 MiB) sheds the oldest images once a request would exceed it, since history is re-sent every turn. The placeholder points back at the file, which a Read can reload.
- **Context accounting is honest.** An image costs a fixed `llm.ImageTokenEstimate` (2000) in compaction's estimate, not its base64 length; compaction clears old image results down to their banner (which names the file) and keeps images out of summary requests.
- **Compaction integrations.** The built-in compactor and the `noa` adapter both preserve images through their projections; under `noa`, images ride outside the text compression model and disappear only when their whole message is compressed away.
- **Transcripts store images inline** (base64) so a resumed session can still show them; that is the documented cost of not maintaining an attachment store. There is deliberately no content-addressed image store, no Files API upload, and no PDF support.

## Scope

Implements the core loop, dual providers, tools, the full permission pipeline, compaction, hooks, subagents, and MCP — plus plan mode, long-term memory, the skill system, background tasks, deferred tools, transcript persistence with resume, and coordinator multi-agent orchestration.
