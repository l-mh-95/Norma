package tool

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	_ "image/gif" // registers the GIF decoder for image.Decode/DecodeConfig
	"image/jpeg"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/Autumn-27/norma/llm"
)

// Image limits. They exist so an agent that wanders into a directory of photos
// cannot hand the model a 12-megapixel picture on every turn: the per-image size
// is bounded, everything larger is downscaled here rather than refused, and what
// the encoder produces is checked against the same cap.
const (
	// MaxImageBytes is the largest ENCODED (base64) image the SDK hands to a
	// model, matching Anthropic's 5 MB per-image request limit. Base64 inflates
	// by ~4/3, so this is roughly a 3.75 MiB source file. Exported because a host
	// attaching an image needs to know the ceiling before it reads one.
	MaxImageBytes = 5 << 20

	// maxImageLongEdge and maxImagePixels are the downscale targets. Providers
	// scale anything larger down server-side anyway (Anthropic: long edge beyond
	// 1568px or ~1.15MP), so doing it here keeps the request smaller rather than
	// losing fidelity for nothing.
	maxImageLongEdge = 1568
	maxImagePixels   = 1152000

	// maxImageFileBytes bounds what is read off disk before any image handling:
	// an oversized file is refused on its stat, never loaded into memory.
	maxImageFileBytes = 64 << 20
	// maxImageDecodePixels bounds the decoded raster. A small file can declare
	// enormous dimensions (a decompression bomb), so the header is checked before
	// the pixels are decoded.
	maxImageDecodePixels = 64_000_000

	imageJPEGQuality         = 85
	imageJPEGFallbackQuality = 80
)

// imageExtensionTypes maps a lower-case extension to the media type it declares.
var imageExtensionTypes = map[string]string{
	".png":  llm.MediaTypePNG,
	".jpg":  llm.MediaTypeJPEG,
	".jpeg": llm.MediaTypeJPEG,
	".gif":  llm.MediaTypeGIF,
	".webp": llm.MediaTypeWebP,
}

// imageMediaTypeByFormat maps the format name image.DecodeConfig/Decode report to
// a media type. WebP is absent: the standard library has no decoder for it.
var imageMediaTypeByFormat = map[string]string{
	"png":  llm.MediaTypePNG,
	"jpeg": llm.MediaTypeJPEG,
	"gif":  llm.MediaTypeGIF,
}

// errNotImage marks a file whose bytes are not a supported image, so the Read
// path can fall through to its ordinary text/binary handling instead of
// reporting a failure.
var errNotImage = fmt.Errorf("not a supported image")

// imagePayload is one image prepared for the model.
type imagePayload struct {
	MediaType string
	Data      []byte
	Width     int
	Height    int
	// OriginalWidth/OriginalHeight are the orientation-applied dimensions before
	// downscaling; zero when the bytes were forwarded untouched.
	OriginalWidth  int
	OriginalHeight int
}

// resized reports whether the payload was downscaled or re-encoded.
func (p imagePayload) resized() bool { return p.OriginalWidth != 0 }

// encodedImageLen is the base64 length of n bytes: the wire cost an inline image
// actually adds to a request.
func encodedImageLen(n int) int { return (n + 2) / 3 * 4 }

// sniffImageMediaType identifies a supported image by file signature. The
// signature is authoritative: a PNG renamed to .jpg must still be read as a PNG,
// and a screenshot saved without an extension must still work.
func sniffImageMediaType(data []byte) (string, bool) {
	hasPrefix := func(prefix ...byte) bool {
		if len(data) < len(prefix) {
			return false
		}
		for i, b := range prefix {
			if data[i] != b {
				return false
			}
		}
		return true
	}
	switch {
	case hasPrefix(0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a):
		return llm.MediaTypePNG, true
	case hasPrefix(0xff, 0xd8, 0xff):
		return llm.MediaTypeJPEG, true
	case len(data) >= 6 && (string(data[:6]) == "GIF87a" || string(data[:6]) == "GIF89a"):
		return llm.MediaTypeGIF, true
	case len(data) >= 12 && string(data[:4]) == "RIFF" && string(data[8:12]) == "WEBP":
		return llm.MediaTypeWebP, true
	}
	return "", false
}

// sniffImagePath reads just the file header and reports its image media type.
func sniffImagePath(path string) (string, bool) {
	f, err := os.Open(path)
	if err != nil {
		return "", false
	}
	defer f.Close()
	head := make([]byte, 512)
	n, _ := f.Read(head)
	if n <= 0 {
		return "", false
	}
	return sniffImageMediaType(head[:n])
}

// ImageBlockFromFile loads an image file into an image content block, applying
// the same downscale and format rules the Read tool uses. It is the helper for a
// host attaching a local picture to a prompt:
//
//	img, err := tool.ImageBlockFromFile("shot.png")
//	for ev := range sess.Prompt(ctx, "what is wrong in this screenshot?", img) { ... }
//
// The returned block carries raw bytes already encoded for the wire; the caller
// does not need to know the file's format or size.
func ImageBlockFromFile(path string) (llm.ContentBlock, error) {
	mediaType, ok := sniffImagePath(path)
	if !ok {
		return llm.ContentBlock{}, fmt.Errorf("tool: %q is not a PNG/JPEG/GIF/WebP image", path)
	}
	info, err := os.Stat(path)
	if err != nil {
		return llm.ContentBlock{}, err
	}
	payload, err := loadImage(path, mediaType, info.Size())
	if err != nil {
		return llm.ContentBlock{}, err
	}
	return llm.ImageBlock(payload.MediaType, payload.Data), nil
}

// loadImage prepares one image file for the model: it forwards the bytes
// untouched when they already fit every limit, and otherwise re-encodes a
// downscaled copy. sniffedType came from the caller's header check; the decoder
// stays authoritative for the real format.
func loadImage(path, sniffedType string, size int64) (imagePayload, error) {
	if size > maxImageFileBytes {
		return imagePayload{}, fmt.Errorf("image is %d bytes, above the %d-byte image read limit", size, maxImageFileBytes)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return imagePayload{}, err
	}
	mediaType := sniffedType

	if mediaType == llm.MediaTypeWebP {
		// No WebP decoder in the standard library: the image can be forward as-is
		// when it fits, but it can neither be verified nor downscaled here.
		if encodedImageLen(len(data)) <= MaxImageBytes {
			return imagePayload{MediaType: mediaType, Data: data, Width: 0, Height: 0}, nil
		}
		return imagePayload{}, fmt.Errorf("WebP image is %d bytes encoded, above the %d-byte limit, and WebP cannot be downscaled locally; convert it to PNG or JPEG", encodedImageLen(len(data)), MaxImageBytes)
	}

	cfg, format, err := image.DecodeConfig(bytes.NewReader(data))
	if err != nil {
		return imagePayload{}, fmt.Errorf("bytes do not decode as a supported PNG/JPEG/GIF image: %w", err)
	}
	if mt, ok := imageMediaTypeByFormat[format]; ok {
		mediaType = mt // the decoder is authoritative over name and signature
	}
	if cfg.Width <= 0 || cfg.Height <= 0 {
		return imagePayload{}, fmt.Errorf("image reports invalid dimensions %dx%d", cfg.Width, cfg.Height)
	}
	if cfg.Width*cfg.Height > maxImageDecodePixels {
		return imagePayload{}, fmt.Errorf("image is %dx%d (%d pixels), above the %d-pixel decode limit; downscale it first", cfg.Width, cfg.Height, cfg.Width*cfg.Height, maxImageDecodePixels)
	}

	// An EXIF orientation other than 1 means the stored raster is not upright. The
	// provider would show it rotated, so it always takes the re-encode path —
	// which is also what drops the (now applied) orientation tag.
	orientation := exifOrientation(data)
	width, height := orientedDims(cfg.Width, cfg.Height, orientation)

	if orientation == 1 && width <= maxImageLongEdge && height <= maxImageLongEdge &&
		width*height <= maxImagePixels && encodedImageLen(len(data)) <= MaxImageBytes {
		return imagePayload{MediaType: mediaType, Data: data, Width: width, Height: height}, nil
	}

	src, decodedFormat, err := image.Decode(bytes.NewReader(data))
	if err != nil {
		return imagePayload{}, fmt.Errorf("bytes do not decode as a supported image: %w", err)
	}
	if mt, ok := imageMediaTypeByFormat[decodedFormat]; ok {
		mediaType = mt
	}
	scale := imageScale(width, height)
	// Floor, not round: rounding up can push the product of the two rounded sides
	// just past the pixel budget (1152270 for a 2000x1500 source). Floored sides can
	// only shrink it.
	dstW := max(1, int(math.Floor(float64(width)*scale)))
	dstH := max(1, int(math.Floor(float64(height)*scale)))
	out, err := encodeImage(scaleImage(src, orientation, dstW, dstH), mediaType)
	if err != nil {
		return imagePayload{}, err
	}
	if encodedImageLen(len(out)) > MaxImageBytes {
		return imagePayload{}, fmt.Errorf("downscaled image is still %d bytes encoded, above the %d-byte limit", encodedImageLen(len(out)), MaxImageBytes)
	}
	payload := imagePayload{MediaType: mediaType, Data: out, Width: dstW, Height: dstH}
	if dstW != width || dstH != height {
		// Record the pre-downscale dimensions only for a real downscale: an
		// orientation fix or a byte-cap re-encode at the same size must not claim
		// the picture was scaled down.
		payload.OriginalWidth, payload.OriginalHeight = width, height
	}
	return payload, nil
}

// imageScale is the downscale factor for an oriented image: the tighter of the
// long-edge and total-pixel budgets, never above 1.
func imageScale(width, height int) float64 {
	scale := 1.0
	if long := max(width, height); long > maxImageLongEdge {
		scale = min(scale, float64(maxImageLongEdge)/float64(long))
	}
	if pixels := width * height; pixels > maxImagePixels {
		scale = min(scale, math.Sqrt(float64(maxImagePixels)/float64(pixels)))
	}
	return scale
}

// orientedDims returns the dimensions a viewer perceives for a raster of
// width×height carrying an EXIF orientation. Orientations 5-8 transpose the axes.
func orientedDims(width, height, orientation int) (int, int) {
	if orientation >= 5 {
		return height, width
	}
	return width, height
}

// encodeImage encodes the prepared raster, preferring the source format: a
// screenshot or diagram stays crisp as PNG, while a photo is smaller as JPEG. If
// PNG cannot fit the byte cap, fall back to JPEG on white (dropping alpha).
func encodeImage(img *image.NRGBA, sourceMediaType string) ([]byte, error) {
	if sourceMediaType == llm.MediaTypeJPEG {
		return encodeJPEG(img, imageJPEGQuality)
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err == nil && encodedImageLen(buf.Len()) <= MaxImageBytes {
		return buf.Bytes(), nil
	}
	return encodeJPEG(flattenOnWhite(img), imageJPEGFallbackQuality)
}

func encodeJPEG(img image.Image, quality int) ([]byte, error) {
	var buf bytes.Buffer
	if err := jpeg.Encode(&buf, img, &jpeg.Options{Quality: quality}); err != nil {
		return nil, fmt.Errorf("encoding image: %w", err)
	}
	return buf.Bytes(), nil
}

// flattenOnWhite composites img over an opaque white background, so a JPEG
// encode of a transparent PNG shows white rather than black where alpha was 0.
func flattenOnWhite(img *image.NRGBA) *image.RGBA {
	b := img.Bounds()
	bg := image.NewRGBA(b)
	draw.Draw(bg, b, image.NewUniform(color.White), image.Point{}, draw.Src)
	draw.Draw(bg, b, img, b.Min, draw.Over)
	return bg
}

// scaleImage orientation-corrects and box-filters src into a dst WxH NRGBA.
//
// The orientation transform is folded into the source-rectangle mapping, so an
// upright re-encode costs no extra full-size copy of the raster on top of the
// flattened source. Colors are averaged alpha-weighted, which keeps edges of a
// transparent image from picking up black.
func scaleImage(src image.Image, orientation, dstW, dstH int) *image.NRGBA {
	sb := src.Bounds()
	sw, sh := sb.Dx(), sb.Dy()
	// dw/dh are the PERCEIVED dimensions: orientations 5-8 transpose the axes, so
	// destination coordinates live in the oriented space and are mapped back
	// per pixel below.
	dw, dh := orientedDims(sw, sh, orientation)
	flat := image.NewNRGBA(image.Rect(0, 0, sw, sh))
	draw.Draw(flat, flat.Bounds(), src, sb.Min, draw.Src)
	dst := image.NewNRGBA(image.Rect(0, 0, dstW, dstH))
	for y := 0; y < dstH; y++ {
		y0 := y * dh / dstH
		y1 := (y + 1) * dh / dstH
		if y1 <= y0 {
			y1 = y0 + 1
		}
		for x := 0; x < dstW; x++ {
			x0 := x * dw / dstW
			x1 := (x + 1) * dw / dstW
			if x1 <= x0 {
				x1 = x0 + 1
			}
			sx0, sx1, sy0, sy1 := sourceRect(orientation, sw, sh, x0, x1, y0, y1)
			if sx1 <= sx0 || sy1 <= sy0 {
				continue
			}
			var sumR, sumG, sumB, sumA uint64
			for sy := sy0; sy < sy1; sy++ {
				row := flat.Pix[sy*flat.Stride+sx0*4 : sy*flat.Stride+sx1*4]
				for i := 0; i+3 < len(row); i += 4 {
					a := uint64(row[i+3])
					sumR += uint64(row[i]) * a
					sumG += uint64(row[i+1]) * a
					sumB += uint64(row[i+2]) * a
					sumA += a
				}
			}
			o := dst.Pix[y*dst.Stride+x*4:]
			count := uint64((sx1 - sx0) * (sy1 - sy0))
			if sumA == 0 {
				o[0], o[1], o[2], o[3] = 0, 0, 0, 0
				continue
			}
			o[0] = uint8(sumR / sumA)
			o[1] = uint8(sumG / sumA)
			o[2] = uint8(sumB / sumA)
			o[3] = uint8(sumA / count)
		}
	}
	return dst
}

// sourceRect maps one destination rectangle (in oriented coordinates) back to
// the stored raster's rectangle, for each EXIF orientation.
func sourceRect(orientation, sw, sh, x0, x1, y0, y1 int) (int, int, int, int) {
	switch orientation {
	case 2: // mirror horizontal
		return sw - x1, sw - x0, y0, y1
	case 3: // rotate 180
		return sw - x1, sw - x0, sh - y1, sh - y0
	case 4: // mirror vertical
		return x0, x1, sh - y1, sh - y0
	case 5: // transpose
		return y0, y1, x0, x1
	case 6: // rotate 90 CW: destination is sh wide, sw tall
		return y0, y1, sh - x1, sh - x0
	case 7: // transverse
		return sw - y1, sw - y0, sh - x1, sh - x0
	case 8: // rotate 270 CW
		return sw - y1, sw - y0, x0, x1
	default:
		return x0, x1, y0, y1
	}
}

// exifOrientation returns the EXIF Orientation tag (1..8) of a JPEG payload, or
// 1 when there is none or it cannot be parsed. Only JPEG is inspected: the other
// supported formats carry no orientation convention in practice. Parsing failure
// is not an error — an unknown orientation simply means "use the bytes as they
// are", which is what a model would see anyway.
func exifOrientation(data []byte) int {
	if len(data) < 4 || data[0] != 0xff || data[1] != 0xd8 {
		return 1
	}
	i := 2
	for i+4 <= len(data) {
		if data[i] != 0xff {
			return 1
		}
		marker := data[i+1]
		// APP1 carries EXIF. Stop at the first segment that starts image data.
		if marker == 0xda || marker == 0xd9 {
			return 1
		}
		segLen := int(binary.BigEndian.Uint16(data[i+2 : i+4]))
		if segLen < 2 || i+2+segLen > len(data) {
			return 1
		}
		payload := data[i+4 : i+2+segLen]
		if marker == 0xe1 && len(payload) >= 6 && string(payload[:6]) == "Exif\x00\x00" {
			return tiffOrientation(payload[6:])
		}
		i += 2 + segLen
	}
	return 1
}

// tiffOrientation walks the TIFF header inside an EXIF payload to IFD0's
// Orientation tag (0x0112).
func tiffOrientation(tiff []byte) int {
	if len(tiff) < 8 {
		return 1
	}
	var order binary.ByteOrder
	switch string(tiff[:2]) {
	case "II":
		order = binary.LittleEndian
	case "MM":
		order = binary.BigEndian
	default:
		return 1
	}
	if order.Uint16(tiff[2:4]) != 42 {
		return 1
	}
	ifd := int(order.Uint32(tiff[4:8]))
	if ifd < 8 || ifd+2 > len(tiff) {
		return 1
	}
	count := int(order.Uint16(tiff[ifd : ifd+2]))
	for e := 0; e < count; e++ {
		off := ifd + 2 + e*12
		if off+12 > len(tiff) {
			return 1
		}
		if order.Uint16(tiff[off:off+2]) != 0x0112 {
			continue
		}
		// SHORT value stored in the first two bytes of the value field (the value
		// field's own byte order follows the TIFF header).
		v := int(order.Uint16(tiff[off+8 : off+10]))
		if v >= 1 && v <= 8 {
			return v
		}
		return 1
	}
	return 1
}

// imageBanner is the model-facing line that precedes an image block. It names the
// file so the model can refer to it later, and — when the picture was downscaled
// — the multiplier that maps coordinates measured on the image back onto the
// original file, which keeps click/screenshot workflows accurate.
func imageBanner(displayPath string, p imagePayload) string {
	var b strings.Builder
	fmt.Fprintf(&b, "[Image: %s (%s", displayPath, p.MediaType)
	if p.Width > 0 && p.Height > 0 {
		fmt.Fprintf(&b, ", %dx%d", p.Width, p.Height)
	}
	fmt.Fprintf(&b, ", %d bytes", len(p.Data))
	if p.resized() {
		fmt.Fprintf(&b, ", downscaled from %dx%d; %s", p.OriginalWidth, p.OriginalHeight,
			coordinateAdvice(p.OriginalWidth, p.OriginalHeight, p.Width, p.Height))
	}
	b.WriteString(")]")
	return b.String()
}

// coordinateAdvice names the multiplier from rendered pixels back to the
// original file. Integer rounding can give the axes slightly different ratios,
// so one value is named only when both round to it.
func coordinateAdvice(origW, origH, curW, curH int) string {
	x := strconv.FormatFloat(float64(origW)/float64(curW), 'f', 2, 64)
	y := strconv.FormatFloat(float64(origH)/float64(curH), 'f', 2, 64)
	if x == y {
		return "multiply coordinates by " + x + " to locate features in the original file"
	}
	return "multiply x coordinates by " + x + " and y coordinates by " + y + " to locate features in the original file"
}

// readImageFile answers a Read of an image file. The model must be able to
// attribute a refusal to its own capability rather than to the file, so a
// text-only run gets an error result explaining exactly that.
func readImageFile(tc *ToolContext, displayPath, path, mediaType string, size int64) (Result, error) {
	if tc == nil || !tc.Vision {
		return Errorf(fmt.Sprintf("Error: cannot read %q as an image: the configured model does not accept image input (set llm.Config.Vision to enable it, or use a vision-capable model)", displayPath)), nil
	}
	payload, err := loadImage(path, mediaType, size)
	if err != nil {
		return Errorf(fmt.Sprintf("Error reading image %s: %v", displayPath, err)), nil
	}
	return Result{Content: []llm.ContentBlock{
		llm.TextBlock(imageBanner(displayPath, payload)),
		llm.ImageBlock(payload.MediaType, payload.Data),
	}}, nil
}

// imageExtension returns the lower-case extension of p, including the dot.
func imageExtension(p string) string { return strings.ToLower(filepath.Ext(p)) }
