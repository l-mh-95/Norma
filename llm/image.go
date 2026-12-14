package llm

import "encoding/base64"

// Image media types every built-in adapter accepts: both the Anthropic Messages
// API and OpenAI's image inputs support exactly these four.
const (
	MediaTypePNG  = "image/png"
	MediaTypeJPEG = "image/jpeg"
	MediaTypeGIF  = "image/gif"
	MediaTypeWebP = "image/webp"
)

// ImageTokenEstimate is the fixed number of context tokens one image block is
// estimated to cost. Providers bill by pixels (Anthropic: width*height/750), but
// tooling that produces images caps them well below 1.15MP (see tool.MaxImageBytes
// and its long-edge target), where that formula stays under ~1535 tokens; 2000 is
// therefore a safe upper bound for a history that may not record pixel sizes.
// Mirrors claude-code's IMAGE_MAX_TOKEN_SIZE.
const ImageTokenEstimate = 2000

// textOnlyImagePlaceholder replaces an image for a model that cannot accept one.
// It names the cause so a host reading a transcript knows why the picture is
// missing, and so a model whose context was recorded against a vision route can
// tell that something was elided rather than never sent.
const textOnlyImagePlaceholder = "[image omitted: the configured model is text-only (set llm.Config.Vision to send images)]"

// budgetImagePlaceholder replaces an image shed to keep one request inside its
// byte budget. It points at the recovery path: the picture is usually still on
// disk, one Read away.
const budgetImagePlaceholder = "[image omitted to fit the request image byte budget; re-read the file to see it again]"

// ImageBlock builds an image block from raw bytes, base64-encoding them for the
// wire. mediaType must be one of MediaTypePNG/JPEG/GIF/WebP.
func ImageBlock(mediaType string, data []byte) ContentBlock {
	return ImageBlockBase64(mediaType, base64.StdEncoding.EncodeToString(data))
}

// ImageBlockBase64 builds an image block from an already base64-encoded payload.
// It is the constructor for callers that hold base64 (an MCP image content item,
// for instance) and must not decode-then-re-encode it.
func ImageBlockBase64(mediaType, data string) ContentBlock {
	return ContentBlock{
		Type:   BlockImage,
		Source: &ImageSource{Type: "base64", MediaType: mediaType, Data: data},
	}
}

// ImageBlockURL builds an image block the provider fetches from url itself. The
// SDK never downloads it: an unreachable URL surfaces as the provider's error.
func ImageBlockURL(url string) ContentBlock {
	return ContentBlock{Type: BlockImage, Source: &ImageSource{Type: "url", URL: url}}
}

// IsSupportedImageMediaType reports whether mediaType is one of the four image
// formats the built-in adapters accept. It lets a tool or host reject an
// unsupported image before it reaches a provider.
func IsSupportedImageMediaType(mediaType string) bool {
	switch mediaType {
	case MediaTypePNG, MediaTypeJPEG, MediaTypeGIF, MediaTypeWebP:
		return true
	default:
		return false
	}
}

// imageURLFor renders one image source as the URL both OpenAI wire formats carry
// (a data URL for an inline image, the untouched URL for a remote one). ok=false
// means the source cannot be expressed on that wire.
func imageURLFor(src *ImageSource) (url string, ok bool) {
	if src == nil {
		return "", false
	}
	switch src.Type {
	case "url":
		if src.URL == "" {
			return "", false
		}
		return src.URL, true
	case "base64":
		if src.Data == "" || !IsSupportedImageMediaType(src.MediaType) {
			return "", false
		}
		return "data:" + src.MediaType + ";base64," + src.Data, true
	default:
		return "", false
	}
}

// UserContent builds a user message from arbitrary blocks, preserving their
// order — the way a host attaches images (or any other non-text block) to a
// prompt.
func UserContent(blocks ...ContentBlock) Message {
	return Message{Role: RoleUser, Content: blocks}
}

// imageBlockSize is the wire cost of one image occurrence: its base64 payload
// for an inline image, its URL for a remote one. The request budget counts this,
// not a decoded byte count, because base64 inflates by ~4/3 and the provider
// limit applies to what is actually sent.
func imageBlockSize(b ContentBlock) int {
	if b.Source == nil {
		return 0
	}
	switch b.Source.Type {
	case "url":
		return len(b.Source.URL)
	default:
		return len(b.Source.Data)
	}
}

// messageHasImage reports whether one message carries a top-level image block —
// the only shape that needs the multi-part content form on the OpenAI wires. A
// tool_result's nested image travels inside that block's own content instead.
func messageHasImage(m Message) bool {
	for _, b := range m.Content {
		if b.Type == BlockImage {
			return true
		}
	}
	return false
}

// countImages returns how many image occurrences msgs holds, nested tool_result
// content included.
func countImages(msgs []Message) int {
	n := 0
	for _, m := range msgs {
		for _, b := range m.Content {
			if b.Type == BlockImage {
				n++
				continue
			}
			if b.Type == BlockToolResult {
				for _, cb := range b.Content {
					if cb.Type == BlockImage {
						n++
					}
				}
			}
		}
	}
	return n
}

// StripImages returns msgs with every image occurrence replaced by
// textOnlyImagePlaceholder. It implements the fail-closed rule for a provider
// built without Config.Vision: history recorded against a vision route (a
// resumed transcript, a subagent call, a compaction replay) must not be sent to
// a model that would reject it, and an empty tool_result.content is itself
// rejected by Anthropic — so images are replaced, never dropped.
//
// Non-destructive, like filterThinkingBlocks: the caller's conversation state is
// never mutated, and msgs comes back unchanged when it holds no images.
func StripImages(msgs []Message) []Message {
	if countImages(msgs) == 0 {
		return msgs
	}
	return rewriteImages(msgs, func(int) (string, bool) {
		return textOnlyImagePlaceholder, true
	})
}

// FitRequestImages returns msgs with the OLDEST image occurrences replaced by
// budgetImagePlaceholder until the total wire cost of the retained images is
// within budget. budget <= 0 disables the projection.
//
// It is a proactive, deterministic alternative to reacting to a provider's
// request-too-large error: images accumulate in a long session (each one is
// re-sent on every turn), and a request that carries too many of them fails
// outright. Newest-first retention matches how the conversation is actually
// used — the picture under discussion is the recent one. A single image whose
// own cost exceeds the budget is dropped too; per-image size is bounded
// separately (tool.MaxImageBytes) so this only bites on a large history.
//
// Non-destructive: see StripImages.
func FitRequestImages(msgs []Message, budget int) []Message {
	if budget <= 0 {
		return msgs
	}
	occ := imageOccurrences(msgs)
	if len(occ) == 0 {
		return msgs
	}
	sizes := make([]int, len(occ))
	total := 0
	for i, b := range occ {
		sizes[i] = imageBlockSize(b)
		total += sizes[i]
	}
	if total <= budget {
		return msgs
	}
	drop := make(map[int]bool, len(occ))
	for i := 0; i < len(occ) && total > budget; i++ {
		drop[i] = true
		total -= sizes[i]
	}
	return rewriteImages(msgs, func(index int) (string, bool) {
		if drop[index] {
			return budgetImagePlaceholder, true
		}
		return "", false
	})
}

// imageOccurrences returns every image block in message order, nested
// tool_result content included (the ordinal indexes match those used by
// rewriteImages).
func imageOccurrences(msgs []Message) []ContentBlock {
	var out []ContentBlock
	for _, m := range msgs {
		for _, b := range m.Content {
			switch b.Type {
			case BlockImage:
				out = append(out, b)
			case BlockToolResult:
				for _, cb := range b.Content {
					if cb.Type == BlockImage {
						out = append(out, cb)
					}
				}
			}
		}
	}
	return out
}

// rewriteImages rebuilds msgs with image occurrences replaced according to
// replace, whose argument is the occurrence's ordinal. The input is never
// mutated and is returned as-is when nothing is replaced.
func rewriteImages(msgs []Message, replace func(index int) (string, bool)) []Message {
	ordinal := 0
	changed := false
	out := make([]Message, len(msgs))
	for i, m := range msgs {
		content := m.Content
		replaced := false
		for j, b := range m.Content {
			switch b.Type {
			case BlockImage:
				text, ok := replace(ordinal)
				ordinal++
				if !ok {
					continue
				}
				if !replaced {
					content = append([]ContentBlock(nil), m.Content...)
					replaced = true
					changed = true
				}
				content[j] = TextBlock(text)
			case BlockToolResult:
				var inner []ContentBlock
				for k, cb := range b.Content {
					if cb.Type != BlockImage {
						continue
					}
					text, ok := replace(ordinal)
					ordinal++
					if !ok {
						continue
					}
					if inner == nil {
						inner = append([]ContentBlock(nil), b.Content...)
					}
					inner[k] = TextBlock(text)
				}
				if inner == nil {
					continue
				}
				if !replaced {
					content = append([]ContentBlock(nil), m.Content...)
					replaced = true
					changed = true
				}
				content[j].Content = inner
			}
		}
		if replaced {
			out[i] = Message{Role: m.Role, Content: content}
		} else {
			out[i] = m
		}
	}
	if !changed {
		return msgs
	}
	return out
}
