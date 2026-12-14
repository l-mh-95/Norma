package noaadapter

import (
	"testing"

	"github.com/Autumn-27/norma/llm"
	"github.com/Autumn-27/norma/noa"
)

const noaPNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="

func imageBlock() llm.ContentBlock {
	return llm.ImageBlockBase64(llm.MediaTypePNG, noaPNG)
}

// hasImageIn walks the blocks (including tool_result content) for an image.
func hasImageIn(msgs []llm.Message) bool {
	for _, m := range msgs {
		for _, b := range m.Content {
			if b.Type == llm.BlockImage {
				return true
			}
			for _, cb := range b.Content {
				if cb.Type == llm.BlockImage {
					return true
				}
			}
		}
	}
	return false
}

// noa's flat model is text-only, so project cannot represent an image. The
// sidecar carries it, and reassembly must put it back — otherwise enabling noa
// would silently blind the model to every picture.
func TestProjectReassembleKeepsImages(t *testing.T) {
	msgs := []llm.Message{
		{Role: llm.RoleUser, Content: []llm.ContentBlock{llm.TextBlock("look at this"), imageBlock()}},
		assistantWith(toolUse("t1", "Read", `{"file_path":"shot.png"}`)),
		{Role: llm.RoleUser, Content: []llm.ContentBlock{{
			Type:      llm.BlockToolResult,
			ToolUseID: "t1",
			Content:   []llm.ContentBlock{llm.TextBlock("[Image: shot.png (image/png, 1x1, 68 bytes)]"), imageBlock()},
		}}},
	}
	cores, sc := Project(msgs)
	if len(sc.Images) != 2 || len(sc.Images[0]) != 1 || len(sc.Images[2]) != 1 {
		t.Fatalf("sidecar images = %+v, want one per message", sc.Images)
	}
	out := Reassemble(cores, msgs, sc, ReassembleOptions{})
	if len(out) != 3 {
		t.Fatalf("reassembled %d messages, want 3: %+v", len(out), out)
	}

	// Top-level image stays on the first user turn, after its text.
	first := out[0]
	if len(first.Content) != 2 || first.Content[0].Type != llm.BlockText || first.Content[1].Type != llm.BlockImage {
		t.Fatalf("top-level image did not round trip: %+v", first.Content)
	}

	// Nested image stays inside the tool_result, after its banner.
	result := out[2].Content[0]
	if result.Type != llm.BlockToolResult || len(result.Content) != 2 {
		t.Fatalf("tool_result = %+v", result)
	}
	if result.Content[0].Type != llm.BlockText || result.Content[1].Type != llm.BlockImage {
		t.Fatalf("nested image did not round trip: %+v", result.Content)
	}
}

// If compression drops the message that held an image, the image goes with it —
// the same outcome as any other compressed-away detail.
func TestReassembleDropsImagesWithTheirMessage(t *testing.T) {
	msgs := []llm.Message{
		{Role: llm.RoleUser, Content: []llm.ContentBlock{llm.TextBlock("an image here"), imageBlock()}},
		userText("later text"),
	}
	cores, sc := Project(msgs)
	if len(cores) != 2 {
		t.Fatalf("cores = %d", len(cores))
	}
	// Keep only the second message's core, as prune would after compressing the first.
	out := Reassemble([]noa.CoreMessage{cores[1]}, msgs, sc, ReassembleOptions{})
	if len(out) != 1 || out[0].Text() != "later text" {
		t.Fatalf("out = %+v", out)
	}
	if hasImageIn(out) {
		t.Fatalf("an image whose message was compressed away reappeared: %+v", out)
	}
}

// The image project cannot see still costs context; the overflow-recovery sizing
// must count it or a request of screenshots looks free.
func TestEstimateMessagesCountsImages(t *testing.T) {
	msgs := []llm.Message{
		{Role: llm.RoleUser, Content: []llm.ContentBlock{llm.TextBlock("abcd"), imageBlock()}},
		{Role: llm.RoleUser, Content: []llm.ContentBlock{{
			Type:      llm.BlockToolResult,
			ToolUseID: "t1",
			Content:   []llm.ContentBlock{llm.TextBlock("abcd"), imageBlock()},
		}}},
	}
	if got, want := estimateMessages(msgs), 2+2*llm.ImageTokenEstimate; got != want {
		t.Fatalf("estimateMessages = %d, want %d", got, want)
	}
}
