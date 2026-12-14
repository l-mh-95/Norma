package compaction

import (
	"context"
	"strconv"
	"strings"
	"testing"

	"github.com/Autumn-27/norma/llm"
)

// imageResult builds the tool result shape an image read produces: a banner
// naming the file, then the picture.
func imageResult(id string) llm.Message {
	return llm.Message{Role: llm.RoleUser, Content: []llm.ContentBlock{{
		Type:      llm.BlockToolResult,
		ToolUseID: id,
		Content: []llm.ContentBlock{
			llm.TextBlock("[Image: shot.png (image/png, 800x600, 12345 bytes)]"),
			llm.ImageBlockBase64(llm.MediaTypePNG, strings.Repeat("A", 1000)),
		},
	}}}
}

// An image's base64 payload is not text. Counting it as characters would
// overstate the context by two orders of magnitude and trigger compaction on a
// single screenshot; the fixed estimate is what keeps the window math honest.
func TestEstimateTokensCountsImagesAtFixedCost(t *testing.T) {
	img := llm.ImageBlockBase64(llm.MediaTypePNG, strings.Repeat("Q", 400_000))
	msgs := []llm.Message{llm.UserContent(llm.TextBlock("abcd"), img)}
	if got, want := EstimateTokens(msgs), 1+llm.ImageTokenEstimate; got != want {
		t.Fatalf("EstimateTokens = %d, want %d (1 text token + image estimate)", got, want)
	}

	nested := []llm.Message{imageResult("t1")}
	if got, want := EstimateTokens(nested), len("[Image: shot.png (image/png, 800x600, 12345 bytes)]")/4+llm.ImageTokenEstimate; got != want {
		t.Fatalf("nested EstimateTokens = %d, want %d", got, want)
	}

	// A plain-text history keeps its exact old estimate.
	text := []llm.Message{llm.UserContent(llm.TextBlock(strings.Repeat("x", 400)))}
	if got := EstimateTokens(text); got != 100 {
		t.Fatalf("text EstimateTokens = %d, want 100", got)
	}
}

// Clearing an image result must keep the banner: it names the file and its
// dimensions, which is the model's only route back to the picture.
func TestMicroCompactPreservesImageBanner(t *testing.T) {
	c := New(Config{ContextWindow: 200000}, nil)
	msgs := []llm.Message{
		{Role: llm.RoleAssistant, Content: []llm.ContentBlock{{Type: llm.BlockToolUse, ID: "r0", Name: "Read"}}},
		imageResult("r0"),
	}
	for i := 1; i <= microKeepRecent; i++ {
		msgs = append(msgs, toolPair("Read", "r"+strconv.Itoa(i), strings.Repeat("y", 200))...)
	}
	out, changed := c.microCompact(msgs)
	if !changed {
		t.Fatal("expected the oldest image result to be cleared")
	}
	cleared := out[1].Content[0]
	if len(cleared.Content) != 2 {
		t.Fatalf("cleared image result = %+v, want banner + marker", cleared.Content)
	}
	if !strings.Contains(cleared.Content[0].Text, "shot.png") {
		t.Fatalf("banner lost: %+v", cleared.Content)
	}
	if cleared.Content[1].Text != microClearedMessage {
		t.Fatalf("marker = %q", cleared.Content[1].Text)
	}
	for _, b := range cleared.Content {
		if b.Type == llm.BlockImage {
			t.Fatal("the image block survived clearing")
		}
	}

	// Second pass: already-cleared, and the banner must not be eaten.
	again, changedAgain := c.microCompact(out)
	if changedAgain {
		t.Fatalf("clearing must be idempotent: %+v", again[1].Content[0].Content)
	}
}

// The summary request must not replay image payloads: the head is already too big,
// and base64 bytes would make that worse. The banner text still records which
// files were looked at.
func TestProviderSummarizerStripsImages(t *testing.T) {
	p := &captureProvider{reply: "Summary:\nlooked at shot.png"}
	msgs := []llm.Message{
		llm.Message{Role: llm.RoleAssistant, Content: []llm.ContentBlock{{Type: llm.BlockToolUse, ID: "t1", Name: "Read"}}},
		imageResult("t1"),
	}
	if _, err := ProviderSummarizer(p, 8000, false)(context.Background(), msgs); err != nil {
		t.Fatalf("summarize: %v", err)
	}
	if len(p.reqs) == 0 {
		t.Fatal("no summary request captured")
	}
	for _, m := range p.reqs[0].Messages {
		for _, b := range m.Content {
			if b.Type == llm.BlockImage {
				t.Fatalf("an image was replayed into the summary request: %+v", m)
			}
			for _, cb := range b.Content {
				if cb.Type == llm.BlockImage {
					t.Fatalf("a nested image was replayed into the summary request: %+v", m)
				}
			}
		}
	}
	if !strings.Contains(p.reqs[0].Messages[1].Content[0].Content[0].Text, "shot.png") {
		t.Fatalf("the image banner did not survive: %+v", p.reqs[0].Messages)
	}
}
