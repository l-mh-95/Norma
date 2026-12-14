package harness

import (
	"context"
	"encoding/json"
	"iter"
	"testing"

	"github.com/Autumn-27/norma/llm"
	"github.com/Autumn-27/norma/permission"
	"github.com/Autumn-27/norma/tool"
)

// recordingModel is scriptedModel plus a log of every request, so a test can
// assert what the model would actually have seen.
type recordingModel struct {
	turns [][]llm.StreamEvent
	calls int
	reqs  []llm.CompletionRequest
}

func (m *recordingModel) call(_ context.Context, req llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
	m.reqs = append(m.reqs, req)
	evs := m.turns[m.calls]
	m.calls++
	return func(yield func(llm.StreamEvent, error) bool) {
		for _, ev := range evs {
			if !yield(ev, nil) {
				return
			}
		}
	}
}

const harnessPNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="

// shotTool returns text plus an image, the shape the Read tool produces for an
// image file, and records the capability flag it was handed.
func shotTool(seenVision *bool) tool.CoreTool {
	return tool.Build(tool.Spec{
		Name:   "Shot",
		Schema: map[string]any{"type": "object"},
		ReadOnly: func(json.RawMessage) bool {
			return true
		},
		Concurrent: func(json.RawMessage) bool {
			return true
		},
		Permissions: func(context.Context, json.RawMessage, permission.Context) permission.Decision {
			return permission.Allowed()
		},
		Run: func(_ context.Context, _ json.RawMessage, tc *tool.ToolContext) (tool.Result, error) {
			*seenVision = tc.Vision
			return tool.Result{Content: []llm.ContentBlock{
				llm.TextBlock("[Image: shot.png (image/png, 1x1, 68 bytes)]"),
				llm.ImageBlockBase64(llm.MediaTypePNG, harnessPNG),
			}}, nil
		},
	})
}

// A tool's image result must reach the NEXT model request inside its tool_result,
// which is how a Read of a picture becomes something the model can look at.
func TestToolImageReachesNextRequest(t *testing.T) {
	var seenVision bool
	m := &recordingModel{turns: [][]llm.StreamEvent{
		toolTurn("c1", "Shot", `{}`),
		textTurn("done"),
	}}
	in := QueryInput{
		Messages:       []llm.Message{llm.UserText("look at this")},
		Tools:          tool.NewRegistry(shotTool(&seenVision)),
		PermissionMode: permission.ModeBypass,
		Vision:         true,
	}
	term := drain(t, in, QueryDeps{CallModel: m.call})
	if term.Reason != ReasonCompleted {
		t.Fatalf("terminal = %+v", term.Reason)
	}
	if !seenVision {
		t.Fatal("ToolContext.Vision was not propagated to the tool")
	}
	if len(m.reqs) != 2 {
		t.Fatalf("model calls = %d, want 2", len(m.reqs))
	}
	var found bool
	for _, msg := range m.reqs[1].Messages {
		for _, b := range msg.Content {
			if b.Type != llm.BlockToolResult {
				continue
			}
			for _, cb := range b.Content {
				if cb.Type == llm.BlockImage {
					found = true
				}
			}
		}
	}
	if !found {
		t.Fatalf("the tool's image block never reached the next request: %+v", m.reqs[1].Messages)
	}
}

// A run without vision support still lets the tool run and answer — the tool
// decides what to return — but it must see Vision=false so it can refuse instead
// of producing content the provider would reject.
func TestToolSeesTextOnlyCapability(t *testing.T) {
	var seenVision = true
	m := &recordingModel{turns: [][]llm.StreamEvent{
		toolTurn("c1", "Shot", `{}`),
		textTurn("done"),
	}}
	in := QueryInput{
		Messages:       []llm.Message{llm.UserText("go")},
		Tools:          tool.NewRegistry(shotTool(&seenVision)),
		PermissionMode: permission.ModeBypass,
	}
	drain(t, in, QueryDeps{CallModel: m.call})
	if seenVision {
		t.Fatal("ToolContext.Vision must default to false (text-only)")
	}
}
