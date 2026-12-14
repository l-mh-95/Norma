package tool

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"image"
	"image/color"
	"image/jpeg"
	"image/png"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/Autumn-27/norma/llm"
)

// writeImage encodes img into path and returns the file bytes.
func writeImage(t *testing.T, path string, encode func(io.Writer) error) []byte {
	t.Helper()
	var buf bytes.Buffer
	if err := encode(&buf); err != nil {
		t.Fatalf("encode image: %v", err)
	}
	if err := os.WriteFile(path, buf.Bytes(), 0o644); err != nil {
		t.Fatalf("write image: %v", err)
	}
	return buf.Bytes()
}

// gradient builds a w×h image with distinct pixels, so re-encoding has real work
// to do and dimension assertions are meaningful.
func gradient(w, h int) *image.NRGBA {
	img := image.NewNRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			img.SetNRGBA(x, y, color.NRGBA{R: uint8(x), G: uint8(y), B: uint8(x ^ y), A: 255})
		}
	}
	return img
}

func writePNGFile(t *testing.T, path string, w, h int) []byte {
	t.Helper()
	return writeImage(t, path, func(wr io.Writer) error { return png.Encode(wr, gradient(w, h)) })
}

func writeJPEGFile(t *testing.T, path string, w, h int) []byte {
	t.Helper()
	return writeImage(t, path, func(wr io.Writer) error {
		return jpeg.Encode(wr, gradient(w, h), &jpeg.Options{Quality: 90})
	})
}

// withEXIFOrientation inserts an APP1/EXIF segment carrying an Orientation tag
// directly after the JPEG's SOI marker — the shape a phone writes.
func withEXIFOrientation(t *testing.T, jpegData []byte, orientation uint16) []byte {
	t.Helper()
	if len(jpegData) < 2 || jpegData[0] != 0xff || jpegData[1] != 0xd8 {
		t.Fatal("not a JPEG")
	}
	// Big-endian TIFF: header (8) + IFD count (2) + one entry (12) + next offset (4).
	tiff := make([]byte, 0, 26)
	tiff = append(tiff, 'M', 'M', 0x00, 0x2a, 0x00, 0x00, 0x00, 0x08)
	tiff = binary.BigEndian.AppendUint16(tiff, 1)           // one IFD entry
	tiff = binary.BigEndian.AppendUint16(tiff, 0x0112)      // Orientation
	tiff = binary.BigEndian.AppendUint16(tiff, 3)           // SHORT
	tiff = binary.BigEndian.AppendUint32(tiff, 1)           // count
	tiff = binary.BigEndian.AppendUint16(tiff, orientation) // value
	tiff = append(tiff, 0x00, 0x00)                         // padding of the value field
	tiff = binary.BigEndian.AppendUint32(tiff, 0)           // no next IFD
	payload := append([]byte("Exif\x00\x00"), tiff...)
	segLen := 2 + len(payload)
	app1 := []byte{0xff, 0xe1, byte(segLen >> 8), byte(segLen)}
	app1 = append(app1, payload...)
	out := make([]byte, 0, len(jpegData)+len(app1))
	out = append(out, jpegData[:2]...)
	out = append(out, app1...)
	out = append(out, jpegData[2:]...)
	return out
}

// imageBlockData decodes an image block back to its raw bytes.
func imageBlockData(t *testing.T, b llm.ContentBlock) []byte {
	t.Helper()
	if b.Type != llm.BlockImage || b.Source == nil {
		t.Fatalf("not an image block: %+v", b)
	}
	data, err := base64.StdEncoding.DecodeString(b.Source.Data)
	if err != nil {
		t.Fatalf("block payload is not base64: %v", err)
	}
	return data
}

func TestSniffImageMediaType(t *testing.T) {
	cases := []struct {
		name string
		data []byte
		want string
	}{
		{"png", []byte{0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a, 0}, llm.MediaTypePNG},
		{"jpeg", []byte{0xff, 0xd8, 0xff, 0xe0}, llm.MediaTypeJPEG},
		{"gif87", []byte("GIF87a...."), llm.MediaTypeGIF},
		{"gif89", []byte("GIF89a...."), llm.MediaTypeGIF},
		{"webp", []byte("RIFF\x00\x00\x00\x00WEBPVP8 "), llm.MediaTypeWebP},
	}
	for _, tc := range cases {
		got, ok := sniffImageMediaType(tc.data)
		if !ok || got != tc.want {
			t.Fatalf("%s: sniffed %q,%v want %q", tc.name, got, ok, tc.want)
		}
	}
	if _, ok := sniffImageMediaType([]byte("hello, world")); ok {
		t.Fatal("plain text sniffed as an image")
	}
	if _, ok := sniffImageMediaType(nil); ok {
		t.Fatal("empty data sniffed as an image")
	}
}

// An image that already fits every limit is forwarded byte for byte: no re-encode,
// no quality loss, nothing to get wrong.
func TestImageBlockFromFilePassesFittingImageThrough(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "small.png")
	raw := writePNGFile(t, path, 20, 10)
	block, err := ImageBlockFromFile(path)
	if err != nil {
		t.Fatalf("ImageBlockFromFile: %v", err)
	}
	if block.Source == nil || block.Source.MediaType != llm.MediaTypePNG {
		t.Fatalf("source = %+v", block.Source)
	}
	if !bytes.Equal(imageBlockData(t, block), raw) {
		t.Fatal("a fitting image was re-encoded instead of forwarded")
	}
}

func TestImageBlockFromFileDownscalesPNG(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "big.png")
	writePNGFile(t, path, 2000, 1500)
	block, err := ImageBlockFromFile(path)
	if err != nil {
		t.Fatalf("ImageBlockFromFile: %v", err)
	}
	data := imageBlockData(t, block)
	if limited := encodedImageLen(len(data)); limited > MaxImageBytes {
		t.Fatalf("encoded size %d exceeds %d", limited, MaxImageBytes)
	}
	cfg, format, err := image.DecodeConfig(bytes.NewReader(data))
	if err != nil {
		t.Fatalf("downscaled bytes do not decode: %v", err)
	}
	if format != "png" {
		t.Fatalf("format = %q, want png for a screenshot-like source", format)
	}
	if max(cfg.Width, cfg.Height) > maxImageLongEdge {
		t.Fatalf("long edge = %d, want <= %d", max(cfg.Width, cfg.Height), maxImageLongEdge)
	}
	if cfg.Width*cfg.Height > maxImagePixels {
		t.Fatalf("pixels = %d, want <= %d", cfg.Width*cfg.Height, maxImagePixels)
	}
	if cfg.Width >= 2000 || cfg.Height >= 1500 {
		t.Fatalf("image was not actually downscaled: %dx%d", cfg.Width, cfg.Height)
	}
}

func TestImageBlockFromFileDownscalesJPEG(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "photo.jpg")
	writeJPEGFile(t, path, 2400, 1600)
	block, err := ImageBlockFromFile(path)
	if err != nil {
		t.Fatalf("ImageBlockFromFile: %v", err)
	}
	data := imageBlockData(t, block)
	cfg, format, err := image.DecodeConfig(bytes.NewReader(data))
	if err != nil {
		t.Fatalf("downscaled bytes do not decode: %v", err)
	}
	if format != "jpeg" || block.Source.MediaType != llm.MediaTypeJPEG {
		t.Fatalf("a JPEG source must stay JPEG, got %q / %q", format, block.Source.MediaType)
	}
	if cfg.Width*cfg.Height > maxImagePixels {
		t.Fatalf("pixels = %d, want <= %d", cfg.Width*cfg.Height, maxImagePixels)
	}
}

// A phone photo's EXIF orientation must be applied: the provider shows the stored
// raster as-is, so re-encoding without the transform would rotate the picture.
func TestImageBlockFromFileAppliesEXIFOrientation(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "portrait.jpg")
	raw := withEXIFOrientation(t, writeJPEGFile(t, path, 4, 2), 6)
	if err := os.WriteFile(path, raw, 0o644); err != nil {
		t.Fatal(err)
	}
	if got := exifOrientation(raw); got != 6 {
		t.Fatalf("exifOrientation = %d, want 6", got)
	}
	block, err := ImageBlockFromFile(path)
	if err != nil {
		t.Fatalf("ImageBlockFromFile: %v", err)
	}
	cfg, _, err := image.DecodeConfig(bytes.NewReader(imageBlockData(t, block)))
	if err != nil {
		t.Fatalf("decode: %v", err)
	}
	if cfg.Width != 2 || cfg.Height != 4 {
		t.Fatalf("oriented dims = %dx%d, want 2x4 (rotated 90°)", cfg.Width, cfg.Height)
	}
}

func TestExifOrientationHandlesAbsentOrBrokenMetadata(t *testing.T) {
	plain := writeJPEGFileBytes(t, 4, 4)
	if got := exifOrientation(plain); got != 1 {
		t.Fatalf("plain JPEG orientation = %d, want 1", got)
	}
	if got := exifOrientation([]byte{0xff, 0xd8, 0xff, 0xe1, 0x00, 0x02}); got != 1 {
		t.Fatalf("truncated APP1 orientation = %d, want 1", got)
	}
	if got := exifOrientation([]byte("GIF89a....")); got != 1 {
		t.Fatalf("non-JPEG orientation = %d, want 1", got)
	}
}

func writeJPEGFileBytes(t *testing.T, w, h int) []byte {
	t.Helper()
	var buf bytes.Buffer
	if err := jpeg.Encode(&buf, gradient(w, h), &jpeg.Options{Quality: 90}); err != nil {
		t.Fatalf("encode jpeg: %v", err)
	}
	return buf.Bytes()
}

// A tiny file can declare an enormous raster. The header is checked before any
// pixels are decoded, so a decompression bomb is refused instead of OOM-ing.
func TestImageBlockFromFileRejectsDecompressionBomb(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "bomb.gif")
	// GIF89a + logical screen descriptor claiming 65535x65535, no global color table.
	head := []byte("GIF89a")
	head = append(head, 0xff, 0xff, 0xff, 0xff, 0x00, 0x00, 0x00)
	if err := os.WriteFile(path, head, 0o644); err != nil {
		t.Fatal(err)
	}
	_, err := ImageBlockFromFile(path)
	if err == nil || !strings.Contains(err.Error(), "decode limit") {
		t.Fatalf("err = %v, want the decode-limit refusal", err)
	}
}

// WebP cannot be decoded with the standard library, so it is forwarded when it
// fits and refused (rather than silently shrunk into something else) when not.
func TestImageBlockFromFileWebP(t *testing.T) {
	dir := t.TempDir()
	small := filepath.Join(dir, "small.webp")
	data := append([]byte("RIFF\x00\x00\x00\x00WEBPVP8 "), bytes.Repeat([]byte{0}, 100)...)
	if err := os.WriteFile(small, data, 0o644); err != nil {
		t.Fatal(err)
	}
	block, err := ImageBlockFromFile(small)
	if err != nil {
		t.Fatalf("ImageBlockFromFile: %v", err)
	}
	if block.Source.MediaType != llm.MediaTypeWebP || !bytes.Equal(imageBlockData(t, block), data) {
		t.Fatal("a fitting WebP must be forwarded unchanged")
	}

	big := filepath.Join(dir, "big.webp")
	large := append([]byte("RIFF\x00\x00\x00\x00WEBPVP8 "), bytes.Repeat([]byte{0}, MaxImageBytes)...)
	if err := os.WriteFile(big, large, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := ImageBlockFromFile(big); err == nil || !strings.Contains(err.Error(), "WebP") {
		t.Fatalf("err = %v, want a WebP-specific refusal", err)
	}
}

func TestImageBlockFromFileRejectsNonImages(t *testing.T) {
	dir := t.TempDir()
	text := filepath.Join(dir, "notes.txt")
	if err := os.WriteFile(text, []byte("just text"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := ImageBlockFromFile(text); err == nil {
		t.Fatal("a text file was accepted as an image")
	}
	if _, err := ImageBlockFromFile(filepath.Join(dir, "absent.png")); err == nil {
		t.Fatal("a missing file was accepted as an image")
	}
}

// callRead invokes the Read tool the way the harness does.
func callRead(t *testing.T, tc *ToolContext, args map[string]any) Result {
	t.Helper()
	input, err := json.Marshal(args)
	if err != nil {
		t.Fatal(err)
	}
	res, err := NewRead().Call(context.Background(), input, tc)
	if err != nil {
		t.Fatalf("Read.Call: %v", err)
	}
	return res
}

func TestReadReturnsImageToVisionModel(t *testing.T) {
	dir := t.TempDir()
	writePNGFile(t, filepath.Join(dir, "shot.png"), 40, 20)
	res := callRead(t, &ToolContext{WorkingDir: dir, Vision: true}, map[string]any{"file_path": "shot.png"})
	if res.IsError {
		t.Fatalf("Read errored: %s", res.Flatten())
	}
	if len(res.Content) != 2 || res.Content[0].Type != llm.BlockText || res.Content[1].Type != llm.BlockImage {
		t.Fatalf("content = %+v", res.Content)
	}
	banner := res.Content[0].Text
	if !strings.Contains(banner, "shot.png") || !strings.Contains(banner, "image/png") || !strings.Contains(banner, "40x20") {
		t.Fatalf("banner = %q", banner)
	}
}

// A text-only model must get an attributable refusal, not a silent placeholder or
// a request the provider will reject.
func TestReadRefusesImageForTextOnlyModel(t *testing.T) {
	dir := t.TempDir()
	writePNGFile(t, filepath.Join(dir, "shot.png"), 10, 10)
	res := callRead(t, &ToolContext{WorkingDir: dir}, map[string]any{"file_path": "shot.png"})
	if !res.IsError {
		t.Fatalf("Read of an image on a text-only model must be an error result: %+v", res)
	}
	if !strings.Contains(res.Flatten(), "does not accept image input") {
		t.Fatalf("refusal = %q, want it to name the model capability", res.Flatten())
	}
}

func TestReadImageReportsExtensionMismatch(t *testing.T) {
	dir := t.TempDir()
	pngBytes := writePNGFile(t, filepath.Join(dir, "really-jpeg.jpg"), 8, 8)
	if err := os.WriteFile(filepath.Join(dir, "really-jpeg.jpg"), pngBytes, 0o644); err != nil {
		t.Fatal(err)
	}
	res := callRead(t, &ToolContext{WorkingDir: dir, Vision: true}, map[string]any{"file_path": "really-jpeg.jpg"})
	if !res.IsError || !strings.Contains(res.Flatten(), "extension") {
		t.Fatalf("res = isError=%v %q, want an extension/format mismatch", res.IsError, res.Flatten())
	}
}

func TestReadImageWithOffsetStillReturnsImage(t *testing.T) {
	dir := t.TempDir()
	writePNGFile(t, filepath.Join(dir, "shot.png"), 12, 12)
	res := callRead(t, &ToolContext{WorkingDir: dir, Vision: true},
		map[string]any{"file_path": "shot.png", "offset": 5, "limit": 2})
	if res.IsError || len(res.Content) != 2 || res.Content[1].Type != llm.BlockImage {
		t.Fatalf("offset/limit changed how an image is read: %+v", res)
	}
}

func TestReadTextFileUnchanged(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "a.txt"), []byte("first\nsecond\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	res := callRead(t, &ToolContext{WorkingDir: dir, Vision: true}, map[string]any{"file_path": "a.txt"})
	if res.IsError {
		t.Fatalf("text read errored: %s", res.Flatten())
	}
	if !strings.Contains(res.Flatten(), "1\tfirst") || !strings.Contains(res.Flatten(), "2\tsecond") {
		t.Fatalf("text read = %q, want line-numbered output", res.Flatten())
	}
}

// The Read result must be a single tool_result carrying text + image, which is the
// shape every adapter knows how to place on its wire.
func TestReadImageResultShape(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "big.png")
	writePNGFile(t, path, 1800, 1400)
	res := callRead(t, &ToolContext{WorkingDir: dir, Vision: true}, map[string]any{"file_path": "big.png"})
	if res.IsError {
		t.Fatalf("Read errored: %s", res.Flatten())
	}
	banner := res.Content[0].Text
	if !strings.Contains(banner, "downscaled from 1800x1400") || !strings.Contains(banner, "multiply") {
		t.Fatalf("banner = %q, want the downscale note and coordinate advice", banner)
	}
}
