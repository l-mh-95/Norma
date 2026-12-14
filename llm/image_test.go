package llm

import (
	"encoding/base64"
	"encoding/json"
	"strings"
	"testing"
)

// pngBytes is the base64 payload of a 1x1 PNG, used everywhere an inline image
// is needed. The bytes are never decoded by the llm package, so any payload
// works; a real one keeps the tests honest about shapes.
const pngBytes = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="

func TestImageBlockConstructors(t *testing.T) {
	raw := []byte{0x89, 'P', 'N', 'G'}
	b := ImageBlock(MediaTypePNG, raw)
	if b.Type != BlockImage || b.Source == nil {
		t.Fatalf("ImageBlock = %+v", b)
	}
	if b.Source.Type != "base64" || b.Source.MediaType != MediaTypePNG {
		t.Fatalf("source = %+v", b.Source)
	}
	if b.Source.Data != base64.StdEncoding.EncodeToString(raw) {
		t.Fatalf("data = %q, want base64 of the raw bytes", b.Source.Data)
	}

	u := ImageBlockURL("https://example.com/a.png")
	if u.Source == nil || u.Source.Type != "url" || u.Source.URL != "https://example.com/a.png" {
		t.Fatalf("ImageBlockURL = %+v", u.Source)
	}

	b64 := ImageBlockBase64(MediaTypeJPEG, pngBytes)
	if b64.Source == nil || b64.Source.Data != pngBytes {
		t.Fatalf("ImageBlockBase64 re-encoded the payload: %+v", b64.Source)
	}

	msg := UserContent(TextBlock("look"), b)
	if msg.Role != RoleUser || len(msg.Content) != 2 || msg.Content[1].Type != BlockImage {
		t.Fatalf("UserContent = %+v", msg)
	}

	for _, mt := range []string{MediaTypePNG, MediaTypeJPEG, MediaTypeGIF, MediaTypeWebP} {
		if !IsSupportedImageMediaType(mt) {
			t.Fatalf("IsSupportedImageMediaType(%q) = false", mt)
		}
	}
	if IsSupportedImageMediaType("image/bmp") || IsSupportedImageMediaType("") {
		t.Fatal("unsupported media type accepted")
	}
}

func imageMessage(text string) Message {
	return UserContent(TextBlock(text), ImageBlockBase64(MediaTypePNG, pngBytes))
}

// decodeJSON unmarshals a request body for structural assertions.
func decodeJSON[T any](t *testing.T, raw []byte) T {
	t.Helper()
	var v T
	if err := json.Unmarshal(raw, &v); err != nil {
		t.Fatalf("decode body: %v (body: %s)", err, raw)
	}
	return v
}

type anthropicBody struct {
	Messages []struct {
		Role    string `json:"role"`
		Content []struct {
			Type   string `json:"type"`
			Text   string `json:"text"`
			Source *struct {
				Type      string `json:"type"`
				MediaType string `json:"media_type"`
				Data      string `json:"data"`
			} `json:"source"`
			Content []json.RawMessage `json:"content"`
		} `json:"content"`
	} `json:"messages"`
}

func TestAnthropicImageBlockOnUserMessage(t *testing.T) {
	p := &anthropicProvider{cfg: Config{Model: "m", Vision: true}}
	raw, err := p.buildBody(CompletionRequest{Messages: []Message{imageMessage("what is this?")}}, false)
	if err != nil {
		t.Fatalf("buildBody: %v", err)
	}
	body := decodeJSON[anthropicBody](t, raw)
	blocks := body.Messages[0].Content
	if len(blocks) != 2 || blocks[0].Type != "text" || blocks[1].Type != "image" {
		t.Fatalf("blocks = %+v", blocks)
	}
	if blocks[1].Source == nil || blocks[1].Source.Type != "base64" || blocks[1].Source.MediaType != MediaTypePNG {
		t.Fatalf("image source = %+v", blocks[1].Source)
	}
	if blocks[1].Source.Data != pngBytes {
		t.Fatalf("image data was not forwarded verbatim")
	}
}

func TestAnthropicToolResultImagePassesThrough(t *testing.T) {
	p := &anthropicProvider{cfg: Config{Model: "m", Vision: true}}
	msgs := []Message{
		{Role: RoleAssistant, Content: []ContentBlock{{Type: BlockToolUse, ID: "t1", Name: "Read", Input: []byte(`{}`)}}},
		{Role: RoleUser, Content: []ContentBlock{{
			Type:      BlockToolResult,
			ToolUseID: "t1",
			Content:   []ContentBlock{TextBlock("[Image: a.png]"), ImageBlockBase64(MediaTypePNG, pngBytes)},
		}}},
	}
	raw, err := p.buildBody(CompletionRequest{Messages: msgs}, false)
	if err != nil {
		t.Fatalf("buildBody: %v", err)
	}
	body := decodeJSON[anthropicBody](t, raw)
	var result []json.RawMessage
	for _, b := range body.Messages[1].Content {
		if b.Type == "tool_result" {
			result = b.Content
		}
	}
	if len(result) != 2 {
		t.Fatalf("tool_result content = %s", result)
	}
	var inner struct {
		Type   string `json:"type"`
		Source *struct {
			MediaType string `json:"media_type"`
		} `json:"source"`
	}
	if err := json.Unmarshal(result[1], &inner); err != nil {
		t.Fatalf("decode nested block: %v", err)
	}
	if inner.Type != "image" || inner.Source == nil || inner.Source.MediaType != MediaTypePNG {
		t.Fatalf("nested image block = %s", result[1])
	}
}

// A provider built without Config.Vision must never put image bytes on the wire,
// whatever the history holds: a resumed transcript, a subagent, a replay.
func TestTextOnlyModelProjectsImagesToPlaceholders(t *testing.T) {
	cases := []struct {
		name string
		body func(*testing.T, []Message) string
	}{
		{"anthropic", func(t *testing.T, msgs []Message) string {
			p := &anthropicProvider{cfg: Config{Model: "m"}}
			raw, err := p.buildBody(CompletionRequest{Messages: msgs}, false)
			if err != nil {
				t.Fatalf("buildBody: %v", err)
			}
			return string(raw)
		}},
		{"openai", func(t *testing.T, msgs []Message) string {
			p := &openaiProvider{cfg: Config{Model: "m"}}
			raw, err := p.buildBody(CompletionRequest{Messages: msgs}, false)
			if err != nil {
				t.Fatalf("buildBody: %v", err)
			}
			return string(raw)
		}},
		{"openai-responses", func(t *testing.T, msgs []Message) string {
			p := &openaiResponsesProvider{cfg: Config{Model: "m"}}
			raw, err := p.buildBody(CompletionRequest{Messages: msgs}, false)
			if err != nil {
				t.Fatalf("buildBody: %v", err)
			}
			return string(raw)
		}},
	}
	msgs := []Message{
		imageMessage("what is this?"),
		{Role: RoleAssistant, Content: []ContentBlock{{Type: BlockToolUse, ID: "t1", Name: "Read", Input: []byte(`{}`)}}},
		{Role: RoleUser, Content: []ContentBlock{{
			Type:      BlockToolResult,
			ToolUseID: "t1",
			Content:   []ContentBlock{TextBlock("[Image: a.png]"), ImageBlockBase64(MediaTypePNG, pngBytes)},
		}}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			body := tc.body(t, msgs)
			if strings.Contains(body, pngBytes) {
				t.Fatalf("image payload reached a text-only model: %s", body)
			}
			if strings.Contains(body, `"image"`) || strings.Contains(body, "input_image") || strings.Contains(body, "image_url") {
				t.Fatalf("image content reached a text-only model: %s", body)
			}
			if !strings.Contains(body, "image omitted") {
				t.Fatalf("no placeholder explaining the omission: %s", body)
			}
		})
	}
}

type openaiBody struct {
	Messages []struct {
		Role       string          `json:"role"`
		Content    json.RawMessage `json:"content"`
		ToolCallID string          `json:"tool_call_id"`
	} `json:"messages"`
}

func openAIContent(t *testing.T, m openaiBody) [][]map[string]any {
	t.Helper()
	out := make([][]map[string]any, len(m.Messages))
	for i, msg := range m.Messages {
		content := strings.TrimSpace(string(msg.Content))
		if !strings.HasPrefix(content, "[") {
			continue
		}
		if err := json.Unmarshal(msg.Content, &out[i]); err != nil {
			t.Fatalf("message %d content: %v (%s)", i, err, content)
		}
	}
	return out
}

func TestOpenAIUserImageBecomesImageURLPart(t *testing.T) {
	p := &openaiProvider{cfg: Config{Model: "m", Vision: true}}
	raw, err := p.buildBody(CompletionRequest{Messages: []Message{imageMessage("what is this?")}}, false)
	if err != nil {
		t.Fatalf("buildBody: %v", err)
	}
	body := decodeJSON[openaiBody](t, raw)
	parts := openAIContent(t, body)
	if len(parts[0]) != 2 {
		t.Fatalf("parts = %+v (content: %s)", parts[0], body.Messages[0].Content)
	}
	if parts[0][0]["type"] != "text" || parts[0][0]["text"] != "what is this?" {
		t.Fatalf("text part = %+v", parts[0][0])
	}
	if parts[0][1]["type"] != "image_url" {
		t.Fatalf("image part = %+v", parts[0][1])
	}
	imageURL, _ := parts[0][1]["image_url"].(map[string]any)
	want := "data:" + MediaTypePNG + ";base64," + pngBytes
	if imageURL["url"] != want {
		t.Fatalf("image url = %v, want data URL", imageURL["url"])
	}
}

// Text-only turns must keep the classic string content: a large population of
// OpenAI-compatible gateways does not accept a content array at all.
func TestOpenAITextOnlyMessageStaysString(t *testing.T) {
	p := &openaiProvider{cfg: Config{Model: "m"}}
	msgs := []Message{UserText("plain"), {Role: RoleAssistant, Content: []ContentBlock{TextBlock("answer")}}}
	raw, err := p.buildBody(CompletionRequest{Messages: msgs}, false)
	if err != nil {
		t.Fatalf("buildBody: %v", err)
	}
	body := decodeJSON[openaiBody](t, raw)
	for i, m := range body.Messages {
		content := strings.TrimSpace(string(m.Content))
		if !strings.HasPrefix(content, `"`) || content != `"`+strings.Trim(content, `"`)+`"` {
			t.Fatalf("message %d content is not a JSON string: %s", i, content)
		}
	}
}

func TestOpenAIToolResultImageIsLifted(t *testing.T) {
	p := &openaiProvider{cfg: Config{Model: "m", Vision: true}}
	msgs := []Message{
		{Role: RoleAssistant, Content: []ContentBlock{{Type: BlockToolUse, ID: "t1", Name: "Read", Input: []byte(`{}`)}}},
		{Role: RoleUser, Content: []ContentBlock{{
			Type:      BlockToolResult,
			ToolUseID: "t1",
			Content:   []ContentBlock{TextBlock("[Image: a.png]"), ImageBlockBase64(MediaTypePNG, pngBytes)},
		}}},
	}
	raw, err := p.buildBody(CompletionRequest{Messages: msgs}, false)
	if err != nil {
		t.Fatalf("buildBody: %v", err)
	}
	body := decodeJSON[openaiBody](t, raw)
	if len(body.Messages) != 3 {
		t.Fatalf("messages = %d, want tool message + lifted user message: %s", len(body.Messages), raw)
	}
	tool := body.Messages[1]
	if tool.Role != "tool" || tool.ToolCallID != "t1" {
		t.Fatalf("tool message = %+v", tool)
	}
	var toolText string
	if err := json.Unmarshal(tool.Content, &toolText); err != nil {
		t.Fatalf("tool content must stay a string: %s", tool.Content)
	}
	if !strings.Contains(toolText, "[Image: a.png]") || !strings.Contains(toolText, "image attached") {
		t.Fatalf("tool text = %q, want banner + lift marker", toolText)
	}
	parts := openAIContent(t, body)[2]
	if len(parts) != 1 || parts[0]["type"] != "image_url" {
		t.Fatalf("lifted user parts = %+v", parts)
	}
}

type responsesBody struct {
	Input []struct {
		Type    string          `json:"type"`
		Role    string          `json:"role"`
		Content json.RawMessage `json:"content"`
		CallID  string          `json:"call_id"`
		Output  json.RawMessage `json:"output"`
	} `json:"input"`
}

func TestResponsesUserImageBecomesInputImage(t *testing.T) {
	p := &openaiResponsesProvider{cfg: Config{Model: "m", Vision: true}}
	raw, err := p.buildBody(CompletionRequest{Messages: []Message{imageMessage("what is this?")}}, false)
	if err != nil {
		t.Fatalf("buildBody: %v", err)
	}
	body := decodeJSON[responsesBody](t, raw)
	if len(body.Input) != 1 || body.Input[0].Role != "user" {
		t.Fatalf("input = %+v", body.Input)
	}
	var parts []map[string]any
	if err := json.Unmarshal(body.Input[0].Content, &parts); err != nil {
		t.Fatalf("content parts: %v (%s)", err, body.Input[0].Content)
	}
	if len(parts) != 2 || parts[0]["type"] != "input_text" || parts[0]["text"] != "what is this?" {
		t.Fatalf("parts = %+v", parts)
	}
	if parts[1]["type"] != "input_image" {
		t.Fatalf("image part = %+v", parts[1])
	}
	if parts[1]["image_url"] != "data:"+MediaTypePNG+";base64,"+pngBytes {
		t.Fatalf("image_url = %v", parts[1]["image_url"])
	}
}

func TestResponsesToolResultImageUsesOutputParts(t *testing.T) {
	p := &openaiResponsesProvider{cfg: Config{Model: "m", Vision: true}}
	msgs := []Message{
		{Role: RoleAssistant, Content: []ContentBlock{{Type: BlockToolUse, ID: "t1", Name: "Read", Input: []byte(`{}`)}}},
		{Role: RoleUser, Content: []ContentBlock{{
			Type:      BlockToolResult,
			ToolUseID: "t1",
			Content:   []ContentBlock{TextBlock("[Image: a.png]"), ImageBlockBase64(MediaTypePNG, pngBytes)},
		}}},
	}
	raw, err := p.buildBody(CompletionRequest{Messages: msgs}, false)
	if err != nil {
		t.Fatalf("buildBody: %v", err)
	}
	body := decodeJSON[responsesBody](t, raw)
	out := body.Input[len(body.Input)-1]
	if out.Type != "function_call_output" || out.CallID != "t1" {
		t.Fatalf("output item = %+v", out)
	}
	var parts []map[string]any
	if err := json.Unmarshal(out.Output, &parts); err != nil {
		t.Fatalf("output parts: %v (%s)", err, out.Output)
	}
	if len(parts) != 2 || parts[0]["type"] != "input_text" || parts[1]["type"] != "input_image" {
		t.Fatalf("output parts = %+v", parts)
	}
}

func TestStripImagesIsNonDestructive(t *testing.T) {
	orig := []Message{
		imageMessage("what is this?"),
		{Role: RoleUser, Content: []ContentBlock{{
			Type:      BlockToolResult,
			ToolUseID: "t1",
			Content:   []ContentBlock{TextBlock("[Image: a.png]"), ImageBlockBase64(MediaTypePNG, pngBytes)},
		}}},
	}
	out := StripImages(orig)
	if len(out) != 2 {
		t.Fatalf("len = %d", len(out))
	}
	for _, m := range out {
		for _, b := range m.Content {
			if b.Type == BlockImage {
				t.Fatalf("image survived StripImages: %+v", m)
			}
			for _, cb := range b.Content {
				if cb.Type == BlockImage {
					t.Fatalf("nested image survived StripImages: %+v", m)
				}
			}
		}
	}
	// The caller's history must be untouched: it may be replayed to another
	// provider, recorded to a transcript, or handed to a subagent.
	if orig[0].Content[1].Type != BlockImage || orig[1].Content[0].Content[1].Type != BlockImage {
		t.Fatalf("StripImages mutated its input: %+v", orig)
	}
	// No images → the same slice comes back.
	plain := []Message{UserText("hi")}
	if got := StripImages(plain); &got[0] != &plain[0] {
		t.Fatal("StripImages copied a message list with no images")
	}
}

func TestFitRequestImagesDropsOldest(t *testing.T) {
	big := strings.Repeat("A", 1000) // base64 payload length is what counts
	newer := ImageBlockBase64(MediaTypePNG, big)
	older := ImageBlockBase64(MediaTypePNG, big)
	msgs := []Message{
		UserContent(TextBlock("first"), older),
		UserContent(TextBlock("second"), newer),
	}
	// Budget fits one image (~1336 bytes once base64/JSON padding is counted).
	out := FitRequestImages(msgs, len(big)+10)
	if len(out) != 2 {
		t.Fatalf("messages changed: %d", len(out))
	}
	if out[0].Content[1].Type == BlockImage {
		t.Fatalf("oldest image was kept: %+v", out[0])
	}
	if out[1].Content[1].Type != BlockImage {
		t.Fatalf("newest image was dropped: %+v", out[1])
	}
	if !strings.Contains(out[0].Content[1].Text, "byte budget") {
		t.Fatalf("placeholder = %q", out[0].Content[1].Text)
	}
	// Non-destructive.
	if msgs[0].Content[1].Type != BlockImage {
		t.Fatal("FitRequestImages mutated its input")
	}
	// Generous budget → untouched.
	if got := FitRequestImages(msgs, 1<<20); &got[0] != &msgs[0] {
		t.Fatal("a fitting request was copied")
	}
	// Zero/negative budget disables the projection.
	if got := FitRequestImages(msgs, 0); &got[0] != &msgs[0] {
		t.Fatal("budget 0 must disable the projection")
	}
}

func TestFitRequestImagesCountsNestedImages(t *testing.T) {
	payload := strings.Repeat("B", 1000)
	msgs := []Message{
		{Role: RoleUser, Content: []ContentBlock{{
			Type:      BlockToolResult,
			ToolUseID: "t1",
			Content:   []ContentBlock{TextBlock("banner"), ImageBlockBase64(MediaTypePNG, payload)},
		}}},
		UserContent(TextBlock("newer"), ImageBlockBase64(MediaTypePNG, payload)),
	}
	out := FitRequestImages(msgs, len(payload)+10)
	if out[0].Content[0].Content[1].Type == BlockImage {
		t.Fatalf("nested image was not counted against the budget: %+v", out[0])
	}
	if out[1].Content[1].Type != BlockImage {
		t.Fatalf("newest image was dropped: %+v", out[1])
	}
}

func TestSupportsVision(t *testing.T) {
	vision := Config{Format: FormatAnthropic, APIKey: "k", Model: "m", Vision: true}
	for _, format := range []Format{FormatAnthropic, FormatOpenAI, FormatOpenAIResponses} {
		cfg := vision
		cfg.Format = format
		p, err := NewProvider(cfg)
		if err != nil {
			t.Fatalf("NewProvider(%s): %v", format, err)
		}
		if !SupportsVision(p) {
			t.Fatalf("%s: Config.Vision=true not reported", format)
		}
		cfg.Vision = false
		p, err = NewProvider(cfg)
		if err != nil {
			t.Fatalf("NewProvider(%s): %v", format, err)
		}
		if SupportsVision(p) {
			t.Fatalf("%s: text-only provider reported vision support", format)
		}
	}
	if SupportsVision(nil) {
		t.Fatal("nil provider reported vision support")
	}
}
