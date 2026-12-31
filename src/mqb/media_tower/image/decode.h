#pragma once
// A request's image on the host, what every vision tower shares: the encoded bytes -> RGB8 as transformers' `load_image`
// gives it, the header's sizes, and the form a processor's patches take. PNG and WebP decodes are bit-exact against it
// (tests/mqb/media_tower/image); JPEG pixels come from stb_image's decoder and differ from libjpeg-turbo's by a few levels (see
// decode_image). A processor's own arithmetic is its model's, over the resize (mqb/media_tower/image/resize.h) and the cut
// (mqb/media_tower/image/patches.h) here.
#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/parallel_for.h"

namespace mqb::media_tower::image {

// The content of a checkpoint as the sidecar's handshake names it: its configuration and weight index, without reading a
// weight and whatever its path.
std::string snapshot_identity(const std::string& snapshot_dir);

// A data URL (data:image/<fmt>;base64,<b64>) or bare base64 -> the encoded bytes. Like transformers' load_image, the
// payload is whatever follows the first comma of a "data:image/" URL; base64.decodebytes ignores characters outside the
// alphabet, so whitespace and line breaks are accepted, and reads nothing after a pad that completes a group. An
// http(s) URL, in any case, is refused: images are not fetched. Throws std::invalid_argument naming what is wrong.
std::vector<uint8_t> decode_data_url(std::string_view url);

// RGB8, row-major, 3 bytes per pixel.
struct Image {
  uint32_t width = 0, height = 0;
  std::vector<uint8_t> rgb;
};
// A picture as transformers' load_image returns it, with the transparency key PIL keeps in its `info`: the RGB colour
// whose pixels are transparent (a PNG gray or RGB tRNS colour, a palette whose tRNS is one 0 among 255s, a GIF's
// transparent index), if the file has one. The pixels are not painted: a pixel of the key's colour is still that colour.
struct Picture {
  Image image;
  std::optional<std::array<uint8_t, 3>> key;
};
// Encoded bytes (PNG, JPEG, still WebP, GIF first frame, BMP) -> RGB8 as the processor reads the picture transformers'
// load_image returns: PIL's Image.open, ImageOps.exif_transpose (JPEG APP1, PNG eXIf and WebP EXIF orientation) and
// convert("RGB") - which drops an alpha channel without compositing it - and then the processor's convert_to_rgb,
// which paints white every pixel of the picture's transparency key (a PNG gray or RGB tRNS colour, a palette whose
// tRNS is one 0 among 255s, a GIF's transparent index). A picture PIL opens as RGBA (a PNG of colour and alpha, 16-bit
// gray and alpha, a WebP with alpha) is composited onto white instead, as vLLM's loader does before the processor (a
// transparent screenshot's background would otherwise reach the model as whatever its hidden colour is). 16-bit
// samples keep their high byte.
// PNG, WebP (libwebp, PIL's own decoder), GIF and BMP are bit-exact against PIL, with one exception: PIL opens a 16-bit
// gray PNG as I;16 and clips it at 255 on the way to RGB, a white page for any picture brighter than 255 of 65,535;
// here it keeps its high byte like every other 16-bit PNG. JPEG differs from libjpeg-turbo's decode by at most 3 levels
// on the test fixtures (IDCT and chroma upsampling rounding; tests/mqb/media_tower/image/image_test.cc).
// Throws std::invalid_argument naming the format when it is not supported (animated WebP, TIFF, AVIF/HEIC, ...), when
// the data is corrupt or truncated, when the decoded picture would exceed max_decoded_pixels or when a JPEG holds more
// than max_jpeg_scans start-of-scan markers; std::bad_alloc when the host memory the picture needs cannot be allocated
// now (the server's state, not the image's fault: its peak is charged from the header, within max_decoded_pixels).
inline constexpr uint64_t max_decoded_pixels = 100'000'000;
// stb_image puts no limit on a progressive JPEG's scans and each scan walks every block: a 485 KB file of 10,000 x
// 10,000 gray pixels with 2,000 refinement scans would decode for minutes. An encoder's progressive JPEG has about 10.
inline constexpr uint32_t max_jpeg_scans = 100;
Image decode_image(std::span<const uint8_t> bytes);
// decode_image's last step: a picture with the pixels of its transparency key painted white.
Image on_white(Picture picture);
// WebP decodes through libwebp 1.x (libwebp.so.7), opened at run time: without it a WebP image is refused (the
// request's 400, saying so) and every other format decodes. Whether it was found.
bool webp_available();
// The helper threads every request's image work shares (decode_image's and the preprocesses' parallel loops), on top of
// each request's own thread: 8, so the host's other cores stay with the engine (experts computed on the host) however many
// requests send images at once.
inline constexpr unsigned image_helper_threads = 8;
common::ThreadBudget& image_threads();
// What becomes of a picture's transparent pixels.
//   Key     as decode_image has it, but the transparency key is returned instead of painted white: for a processor that fills
//           the key's pixels with something else (a checkerboard)
//   White   every one is composited onto white, and no key is left: PIL's convert("RGBA") pasted onto a white picture. A gray
//           picture's alpha, a palette's (each index its own) and a 32-bit BMP's under an alpha mask count too; a key
//           of a 16-bit colour is one only where its values are a byte's
enum class Transparency { Key, White };
// The same bytes decoded so, with the same refusals.
Picture decode_picture(std::span<const uint8_t> bytes, Transparency transparency = Transparency::Key);

// What an image's header says, read without decoding a pixel: the format and the size decode_image returns (after the
// EXIF orientation, whose values 5 to 8 swap width and height). With its processor's grid it counts an image's
// tokens, so a request can be refused before any of its images is decoded.
struct ImageInfo {
  const char* format = "";   // "PNG", "JPEG", "GIF", "BMP" or "WebP"
  uint32_t width = 0, height = 0;
  // The host memory decode_image and decode_picture hold at their peak, read from the header: the decoder's own
  // buffers (a 16-bit RGBA PNG's inflated stream and unfiltered picture, 16 bytes a pixel; a progressive 4:4:4 JPEG's
  // planes, coefficients and output, 12; stb's picture beside its copy, 6; a lossless WebP's, 7), the returned picture
  // included. tests/mqb/media_tower/image/hostile_image_test.cc reads every decode path's peak heap against it.
  uint64_t peak_bytes = 0;
};
// Throws decode_image's refusals that need no decode: the format, a truncated or corrupt header, max_decoded_pixels,
// more pixels than the file's bytes can code, an animated WebP, and a JPEG of more than max_jpeg_scans scans or cut
// before its end-of-image marker (one pass over the bytes). decode_image runs it first.
ImageInfo probe_image(std::span<const uint8_t> bytes, Transparency transparency = Transparency::Key);

// A picture's grid in patches, one frame.
struct PatchGrid {
  uint32_t t = 1, h = 0, w = 0;
  uint32_t tokens(uint32_t merge) const { return t * h * w / (merge * merge); }   // the image's tokens in the prompt
  bool operator==(const PatchGrid&) const = default;
};

// A processor's output for one image: bf16 values in the order its tower reads them, the processor's float32
// pixel_values rounded to bf16 (round to nearest even), what the model's cast to the tower's dtype feeds it.
// digest = sha256(grid_t, grid_h, grid_w as little-endian uint32 || the sha256 of each 1 MiB chunk of the bf16 patches as
// little-endian words, in order): what the tower sees, the prefix cache's key for the image's tokens. The chunks are
// hashed on several threads; the digest does not depend on how many.
struct Patches {
  uint32_t grid_t = 0, grid_h = 0, grid_w = 0;
  std::vector<uint16_t> bf16;
  std::array<uint8_t, 32> digest{};
  uint32_t tokens(uint32_t merge) const { return grid_t * grid_h * grid_w / (merge * merge); }
};
// The digest above, from a grid and the bf16 patches: the key a processor's own patches are hashed to.
std::array<uint8_t, 32> patches_digest(uint32_t grid_t, uint32_t grid_h, uint32_t grid_w, std::span<const uint16_t> bf16);
}  // namespace mqb::media_tower::image
