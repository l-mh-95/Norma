package mcp

import (
	"bufio"
	"context"
	"encoding/json"
	"io"
	"strings"
	"testing"

	"github.com/Autumn-27/norma/llm"
	"github.com/Autumn-27/norma/tool"
)

// pngB64 is a 1x1 PNG payload; the fake server echoes it as image content.
const pngB64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="

func TestInProcessServerNamingAndCall(t *testing.T) {
	tools := InProcessServer("calc", []InProcessTool{{
		Name:        "add",
		Description: "add",
		Schema:      map[string]any{"type": "object"},
		Handler: func(_ context.Context, args json.RawMessage) (string, error) {
			var a struct{ A, B float64 }
			json.Unmarshal(args, &a)
			return "sum", nil
		},
	}})
	if len(tools) != 1 || tools[0].Name() != "mcp__calc__add" {
		t.Fatalf("naming wrong: %v", tools[0].Name())
	}
	res, _ := tools[0].Call(context.Background(), []byte(`{"a":1,"b":2}`), nil)
	if res.Flatten() != "sum" {
		t.Fatalf("call result: %q", res.Flatten())
	}
}

// fakeServer speaks just enough MCP JSON-RPC to satisfy initialize, tools/list,
// and tools/call, over the provided pipes.
func fakeServer(in io.Reader, out io.Writer) {
	sc := bufio.NewScanner(in)
	enc := json.NewEncoder(out)
	for sc.Scan() {
		var req map[string]any
		if json.Unmarshal(sc.Bytes(), &req) != nil {
			continue
		}
		id, hasID := req["id"]
		method, _ := req["method"].(string)
		if !hasID {
			continue // notification
		}
		var result any
		switch method {
		case "initialize":
			result = map[string]any{"protocolVersion": "2024-11-05"}
		case "tools/list":
			result = map[string]any{"tools": []any{map[string]any{
				"name": "echo", "description": "echoes", "inputSchema": map[string]any{"type": "object"},
			}}}
		case "tools/call":
			result = map[string]any{"content": []any{
				map[string]any{"type": "text", "text": "echoed!"},
				map[string]any{"type": "image", "data": pngB64, "mimeType": "image/png"},
			}}
		}
		enc.Encode(map[string]any{"jsonrpc": "2.0", "id": id, "result": result})
	}
}

func TestStdioClientOverPipes(t *testing.T) {
	cReader, sWriter := io.Pipe() // server -> client
	sReader, cWriter := io.Pipe() // client -> server
	go fakeServer(sReader, sWriter)

	ctx := context.Background()
	client, err := newClientWithConn(ctx, "srv", cReader, cWriter, nil)
	if err != nil {
		t.Fatalf("init: %v", err)
	}
	tools, err := client.Tools(ctx)
	if err != nil {
		t.Fatalf("tools: %v", err)
	}
	if len(tools) != 1 || tools[0].Name() != "mcp__srv__echo" {
		t.Fatalf("tool naming: %+v", tools)
	}
	res, err := tools[0].Call(ctx, []byte(`{"msg":"hi"}`), nil)
	if err != nil {
		t.Fatalf("call: %v", err)
	}
	if !strings.Contains(res.Flatten(), "echoed!") {
		t.Fatalf("call result: %q", res.Flatten())
	}
}

// callViaFakeTool drives one tools/call through the in-memory fake server with
// the given ToolContext, returning the wrapped tool's result.
func callViaFakeTool(t *testing.T, tc *tool.ToolContext) tool.Result {
	t.Helper()
	cReader, sWriter := io.Pipe()
	sReader, cWriter := io.Pipe()
	go fakeServer(sReader, sWriter)
	ctx := context.Background()
	client, err := newClientWithConn(ctx, "srv", cReader, cWriter, nil)
	if err != nil {
		t.Fatalf("init: %v", err)
	}
	tools, err := client.Tools(ctx)
	if err != nil {
		t.Fatalf("tools: %v", err)
	}
	res, err := tools[0].Call(ctx, []byte(`{}`), tc)
	if err != nil {
		t.Fatalf("call: %v", err)
	}
	return res
}

// An MCP image content item becomes an image block for a vision model, so a
// screenshot tool's picture is something the model can actually look at.
func TestMCPImageContentBecomesImageBlock(t *testing.T) {
	res := callViaFakeTool(t, &tool.ToolContext{Vision: true})
	var images int
	for _, b := range res.Content {
		if b.Type == llm.BlockImage {
			images++
			if b.Source == nil || b.Source.MediaType != llm.MediaTypePNG || b.Source.Data != pngB64 {
				t.Fatalf("image block = %+v, want the MCP payload verbatim", b.Source)
			}
		}
	}
	if images != 1 {
		t.Fatalf("image blocks = %d, want 1: %+v", images, res.Content)
	}
	if !strings.Contains(res.Flatten(), "echoed!") {
		t.Fatalf("text content lost: %q", res.Flatten())
	}
}

// A text-only model must not receive the image; it gets a marker instead.
func TestMCPImageContentOmittedWithoutVision(t *testing.T) {
	res := callViaFakeTool(t, &tool.ToolContext{})
	for _, b := range res.Content {
		if b.Type == llm.BlockImage {
			t.Fatalf("an image reached a text-only model: %+v", res.Content)
		}
	}
	if !strings.Contains(res.Flatten(), "image content omitted") {
		t.Fatalf("flattened = %q, want an omission marker", res.Flatten())
	}
}
