package agentcore

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"io"
	"iter"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/Autumn-27/norma/harness"
	"github.com/Autumn-27/norma/llm"
	"github.com/Autumn-27/norma/permission"
	"github.com/Autumn-27/norma/tool"
	"github.com/Autumn-27/norma/transcript"
)

const visionPNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="

// visionProvider builds a real provider (so the capability probe is exercised)
// without ever reaching the network: the call is overridden by Deps.
func visionProvider(t *testing.T, vision bool) llm.Provider {
	t.Helper()
	p, err := llm.NewProvider(llm.Config{
		Format: llm.FormatAnthropic, BaseURL: "http://127.0.0.1:1", APIKey: "k", Model: "m", Vision: vision,
	})
	if err != nil {
		t.Fatalf("NewProvider: %v", err)
	}
	return p
}

// scripted turns, shared by the vision tests.
func scriptedDeps(turns ...[]llm.StreamEvent) harness.QueryDeps {
	var n int
	return harness.QueryDeps{CallModel: func(_ context.Context, _ llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
		evs := turns[n]
		n++
		return func(yield func(llm.StreamEvent, error) bool) {
			for _, e := range evs {
				if !yield(e, nil) {
					return
				}
			}
		}
	}}
}

func drainAll(t *testing.T, s *Session, input string, attachments ...llm.ContentBlock) {
	t.Helper()
	for _, err := range s.Prompt(context.Background(), input, attachments...) {
		if err != nil {
			t.Fatalf("prompt: %v", err)
		}
	}
}

// Attachments ride the same user message as the prompt text, after it.
func TestPromptAttachmentsShapeUserMessage(t *testing.T) {
	img := llm.ImageBlockBase64(llm.MediaTypePNG, visionPNG)
	s := NewSession(Options{
		Provider:       visionProvider(t, true),
		SystemPrompt:   []string{"sys"},
		Tools:          []tool.CoreTool{},
		PermissionMode: permission.ModeBypass,
		Deps:           scriptedDeps(textTurn("ok")),
	})
	drainAll(t, s, "what is this?", img)

	msgs := s.Messages()
	if len(msgs) != 2 {
		t.Fatalf("messages = %d, want user + assistant", len(msgs))
	}
	user := msgs[0]
	if user.Role != llm.RoleUser || len(user.Content) != 2 {
		t.Fatalf("user message = %+v", user)
	}
	if user.Content[0].Type != llm.BlockText || user.Content[0].Text != "what is this?" {
		t.Fatalf("text block = %+v", user.Content[0])
	}
	if user.Content[1].Type != llm.BlockImage || user.Content[1].Source == nil {
		t.Fatalf("image block = %+v", user.Content[1])
	}
	data, err := base64.StdEncoding.DecodeString(user.Content[1].Source.Data)
	if err != nil || len(data) == 0 {
		t.Fatalf("image payload lost: %v", err)
	}
}

// The provider's declared capability is what gates image-producing tools.
func TestVisionDerivedFromProvider(t *testing.T) {
	for _, vision := range []bool{true, false} {
		var seen *bool
		var got bool
		shot := tool.Build(tool.Spec{
			Name:   "Shot",
			Schema: map[string]any{"type": "object"},
			Permissions: func(context.Context, json.RawMessage, permission.Context) permission.Decision {
				return permission.Allowed()
			},
			Run: func(_ context.Context, _ json.RawMessage, tc *tool.ToolContext) (tool.Result, error) {
				got = tc.Vision
				seen = &got
				return tool.Text("ok"), nil
			},
		})
		s := NewSession(Options{
			Provider:       visionProvider(t, vision),
			SystemPrompt:   []string{"sys"},
			Tools:          []tool.CoreTool{shot},
			PermissionMode: permission.ModeBypass,
			Deps: scriptedDeps(
				toolTurn("c1", "Shot", `{}`),
				textTurn("done"),
			),
		})
		drainAll(t, s, "take a shot")
		if seen == nil {
			t.Fatalf("vision=%v: the tool never ran", vision)
		}
		if got != vision {
			t.Fatalf("vision=%v: ToolContext.Vision = %v", vision, got)
		}
	}
}

// Attachments on a text-only provider are omitted at the provider boundary, so the
// run still succeeds; the host is told once, not on every prompt.
func TestAttachmentsWithoutVisionWarnsOnce(t *testing.T) {
	var warnings []string
	s := NewSession(Options{
		Provider:       visionProvider(t, false),
		SystemPrompt:   []string{"sys"},
		Tools:          []tool.CoreTool{},
		PermissionMode: permission.ModeBypass,
		OnWarn:         func(msg string) { warnings = append(warnings, msg) },
		Deps: scriptedDeps(
			textTurn("one"),
			textTurn("two"),
		),
	})
	img := llm.ImageBlockBase64(llm.MediaTypePNG, visionPNG)
	drainAll(t, s, "first", img)
	drainAll(t, s, "second", img)
	if len(warnings) != 1 {
		t.Fatalf("warnings = %v, want exactly one", warnings)
	}
	if !strings.Contains(warnings[0], "vision") {
		t.Fatalf("warning = %q, want it to name the missing capability", warnings[0])
	}
}

// An image in the conversation survives a transcript round trip: a resumed
// session must still be able to show the model what was looked at.
func TestTranscriptRoundTripsImage(t *testing.T) {
	store := transcript.NewStore(t.TempDir())
	opts := Options{
		Provider:       visionProvider(t, true),
		SystemPrompt:   []string{"sys"},
		Tools:          []tool.CoreTool{},
		PermissionMode: permission.ModeBypass,
		Transcript:     store,
		Deps:           scriptedDeps(textTurn("got it")),
	}
	s := NewSession(opts)
	sid := s.SessionID()
	img := llm.ImageBlockBase64(llm.MediaTypePNG, visionPNG)
	drainAll(t, s, "look", img)

	resumed := NewSession(opts)
	if err := resumed.Resume(sid); err != nil {
		t.Fatalf("Resume: %v", err)
	}
	var found bool
	for _, m := range resumed.Messages() {
		for _, b := range m.Content {
			if b.Type == llm.BlockImage && b.Source != nil && b.Source.Data == visionPNG {
				found = true
			}
		}
	}
	if !found {
		t.Fatalf("the image did not survive the transcript round trip: %+v", resumed.Messages())
	}
}

// End to end over the real Anthropic wire: the agent Reads an image file, and the
// NEXT request carries an image content block with the file's actual bytes. This
// is the feature as a user experiences it — "look at shot.png" — with every layer
// in between (loop, tool, message model, adapter) exercised.
func TestReadImageEndToEndOnWire(t *testing.T) {
	dir := t.TempDir()
	raw, err := base64.StdEncoding.DecodeString(visionPNG)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "shot.png"), raw, 0o644); err != nil {
		t.Fatal(err)
	}

	var bodies []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		bodies = append(bodies, string(body))
		if len(bodies) == 1 {
			// Turn 1: the model asks to read the picture.
			w.Write([]byte(sse(
				`data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"t1","name":"Read"}}`, ``,
				`data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"file_path\":\"shot.png\"}"}}`, ``,
				`data: {"type":"message_delta","delta":{"stop_reason":"tool_use"}}`, ``,
				`data: {"type":"message_stop"}`, ``,
			)))
			return
		}
		w.Write([]byte(sse(
			`data: {"type":"content_block_start","index":0,"content_block":{"type":"text"}}`, ``,
			`data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"I can see it."}}`, ``,
			`data: {"type":"message_delta","delta":{"stop_reason":"end_turn"}}`, ``,
			`data: {"type":"message_stop"}`, ``,
		)))
	}))
	defer srv.Close()

	prov, err := llm.NewProvider(llm.Config{
		Format: llm.FormatAnthropic, BaseURL: srv.URL, APIKey: "k", Model: "m", Vision: true,
	})
	if err != nil {
		t.Fatalf("NewProvider: %v", err)
	}
	s := NewSession(Options{
		Provider:       prov,
		SystemPrompt:   []string{"sys"},
		PermissionMode: permission.ModeBypass,
		WorkingDir:     dir,
	})
	var answer string
	for ev, err := range s.Prompt(context.Background(), "look at shot.png") {
		if err != nil {
			t.Fatalf("prompt: %v", err)
		}
		if ev.Kind == harness.KindText {
			answer += ev.Text
		}
	}
	if answer != "I can see it." {
		t.Fatalf("answer = %q", answer)
	}
	if len(bodies) != 2 {
		t.Fatalf("model calls = %d, want 2", len(bodies))
	}
	second := bodies[1]
	if !strings.Contains(second, `"type":"image"`) || !strings.Contains(second, `"media_type":"image/png"`) {
		t.Fatalf("the image never reached the wire: %s", second)
	}
	if !strings.Contains(second, visionPNG) {
		t.Fatalf("the image payload on the wire is not the file's bytes: %s", second)
	}
}
