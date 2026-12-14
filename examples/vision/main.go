// Example vision shows the two ways a picture reaches a model through Norma:
//
//  1. the host attaches one to a prompt (tool.ImageBlockFromFile), and
//  2. the agent reads one itself with the Read tool, which returns image
//     content for PNG/JPEG/GIF/WebP files.
//
// Both paths end in the same neutral image block, which each wire format encodes
// natively (Anthropic image blocks, OpenAI image_url / input_image parts). The
// model must be declared vision-capable via llm.Config.Vision — without it,
// images are projected away with an explanatory placeholder.
//
// Usage: AGENT_MODEL=gpt-4o go run ./examples/vision ./shot.png "what is wrong here?"
package main

import (
	"context"
	"fmt"
	"os"

	"github.com/Autumn-27/norma/agentcore"
	"github.com/Autumn-27/norma/harness"
	"github.com/Autumn-27/norma/llm"
	"github.com/Autumn-27/norma/permission"
	"github.com/Autumn-27/norma/tool"
)

func main() {
	imagePath := "shot.png"
	prompt := "What is in this image? Then read any other image file in the working directory and describe it."
	if len(os.Args) > 1 {
		imagePath = os.Args[1]
	}
	if len(os.Args) > 2 {
		prompt = os.Args[2]
	}

	// Vision must be declared: it cannot be probed over either wire format, and a
	// text-only model rejects image content on every turn.
	prov, err := llm.NewProvider(llm.Config{
		Format: llm.FormatOpenAI, // or llm.FormatAnthropic / llm.FormatOpenAIResponses
		Model:  envOr("AGENT_MODEL", "gpt-4o"),
		Vision: true,
	})
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}

	sess := agentcore.NewSession(agentcore.Options{
		Provider:       prov,
		SystemPrompt:   []string{"You are a precise image analyst. Describe only what you can actually see, and say when an image was downscaled or not available."},
		PermissionMode: permission.ModeBypass, // Read on an image is read-only; bypass keeps the demo non-interactive
		OnWarn:         func(msg string) { fmt.Fprintln(os.Stderr, "warning:", msg) },
	})
	defer sess.Close()

	// Path 1: the host hands the model a picture. Attachment loading sniffs the
	// format and downscales anything over the provider-friendly size.
	attachments := []llm.ContentBlock(nil)
	img, err := tool.ImageBlockFromFile(imagePath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "warning: %v (continuing without the attachment)\n", err)
	} else {
		attachments = append(attachments, img)
	}

	// Path 2: the agent reads images itself — the Read tool returns image content
	// for image files, so "look at ./a.png" needs no host-side work at all.
	for ev, err := range sess.Prompt(context.Background(), prompt, attachments...) {
		if err != nil {
			fmt.Fprintln(os.Stderr, "error:", err)
			os.Exit(1)
		}
		switch ev.Kind {
		case harness.KindText:
			fmt.Print(ev.Text)
		case harness.KindToolUse:
			fmt.Printf("\n· %s\n", ev.ToolUse.Name)
		case harness.KindToolResult:
			kind := "text"
			for _, b := range ev.ToolResult.Content {
				if b.Type == llm.BlockImage {
					kind = "image"
				}
			}
			fmt.Printf("  ↳ %s result (%s)\n", kind, map[bool]string{true: "error", false: "ok"}[ev.ToolResult.IsError])
		}
	}
	fmt.Println()
}

func envOr(k, def string) string {
	if v := os.Getenv(k); v != "" {
		return v
	}
	return def
}
