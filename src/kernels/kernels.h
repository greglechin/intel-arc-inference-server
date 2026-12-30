#pragma once
#include <set>
#include <string>
#include <vector>

#include "kernels/shape_suffix.h"
#include "kernels/table_text.h"
#include "kernels/variant_table.h"
#include "kernels/xe_cores.h"

// What every folder's names stand on: where the binaries are, the control block's words, a request row's words.
namespace kernels {

// Absolute path of the build's compiled device binaries, as compiled in; defined in the build's generated
// kernel_dir.cc, which b70_target_kernel_dir in CMake links.
const char* compiled_kernel_dir();

// The directory kernels are read from: the compiled-in path when it exists (the Docker image, a build tree),
// else <the executable's directory>/../kernels (an extracted release tarball, found through /proc/self/exe).
// resolve_kernel_dir is the lookup itself, pure apart from the two paths, so a host test drives it; kernel_dir()
// applies it to this process and throws one plain sentence naming both places when neither exists.
std::string resolve_kernel_dir(const std::string& compiled, const std::string& exe_path);
const std::string& kernel_dir();

// <dir>/<variant>.bin, or <dir>/extra_<variant>.bin where the build holds one (the end of src/kernels/CMakeLists.txt):
// the same entries and arguments, the same output bytes. B70_EXTRA_KERNELS=0 always loads <variant>.bin.
std::string variant_path(const std::string& dir, const std::string& variant);

// Absolute path of a compiled device binary by variant name: variant_path in kernel_dir(). Every question whether a
// binary is built and every load goes through here (or variant_for).
std::string path(const std::string& variant);
// From here on every variant asked for is written into `into` too (null: none): what a test holds against the build.
void record_asked(std::set<std::string>* into);

// <dir>/kernels.list names every binary a whole build holds; the kernel_list target writes it, in a build of everything. The names it lists
// that <dir> does not hold: none where there is no list, as in a build of a few targets.
std::vector<std::string> missing_listed(const std::string& dir);
// What a start looks at before it loads anything: throws where the build lists a binary it does not hold, naming it, so
// that a kernel is never found missing during a request and never replaced by another way of computing.
void check_whole_build();

// The variant to load for one use of `variant`: "<use>_<variant>" where the build holds <dir>/<use>_<variant>.bin - a
// second binary with the same entries and arguments, the same output bytes - else `variant` itself, as with
// B70_EXTRA_KERNELS=0.
std::string variant_for(const std::string& dir, const std::string& use, const std::string& variant);
std::string variant_for(const std::string& use, const std::string& variant);   // in kernel_dir()

namespace ctrl_index {
// The control block as the kernels see it: `mqb::blocks::Control`
// (src/mqb/blocks/control.h) indexed as a flat `uint` array. The device side gets
// these numbers from ONE place - the `CTRL_DEFINES` line in
// src/kernels/CMakeLists.txt - and this is the host mirror, checked against
// `offsetof(mqb::blocks::Control, …)` by tests/kernels/argmax_test.cc (and by the
// capture unit). Keep the three in step; a mismatch is a silently wrong token.
inline constexpr unsigned kPos = 0;         // Control::pos
inline constexpr unsigned kNActive = 1;     // Control::n_active
inline constexpr unsigned kCurToken = 2;    // Control::cur_token[8]
inline constexpr unsigned kOutToken = 10;   // Control::out_token[8]
inline constexpr unsigned kDebugFlag = 18;  // Control::debug_flag
inline constexpr unsigned kGdnLive = 19;    // Control::gdn_live (SPEC_SLOTS only)
inline constexpr unsigned kGdnPend = 30;    // Control::gdn_pend (delta/step.cl's DEFERRED build, CTRL_PEND)
inline constexpr unsigned kDraftStat = 28;  // Control::draft_stat[2] (drafter/mtp_confidence.cl's CTRL_DSTAT)
inline constexpr unsigned kWideCur = 32;    // Control::wide_cur[16] (the 16-row builds' CTRL_CUR)
inline constexpr unsigned kWideOut = 48;    // Control::wide_out[16] (their CTRL_OUT)
inline constexpr unsigned kDeepCur = 64;    // Control::deep_cur[64] (the 32- / 64-row builds' CTRL_CUR)
inline constexpr unsigned kDeepOut = 128;   // Control::deep_out[64] (their CTRL_OUT)
inline constexpr unsigned kTree = 64;       // Control::tree over deep_cur (the TREE builds' CTRL_TREE, drafter/tree_desc.h)
inline constexpr unsigned kRingCommit = 31; // Control::ring_commit (delta/ring_commit.cl's CTRL_RC)
}  // namespace ctrl_index

// The int8 prompt pass's operands from fp32 (mqb/prefill/fp32_operands.h): a producer's or quantiser's binary
// `v` in its fp32 form, `v`_F32 - linear/rotate_quantise.h's rotation and quantisation of the producer's fp32 value (residual_prompt_fold_norm_quant,
// residual_prompt_norm_quant, delta_prompt_head's and attention_prompt_composed's had entries, attention_prompt_gate_kv8_quant), the SiLU epilogue's fp32 rows
// (linear_prompt_int8[_M128]_SILU_F32) and the quantiser reading them (linear_prompt_int8_quant_K<K>_F32). The entries keep their names.
inline std::string fp32_form(const std::string& v, bool fp32) { return fp32 ? v + "_F32" : v; }

// residual_prompt_fold_norm_quant / residual_prompt_norm_quant's fp32 form that also writes the bf16 rows x (NORM_X: GDN's a||b reads
// them) - the input norm before qkv||z.
inline std::string fp32_x_form(const std::string& v) { return v + "_F32_X"; }

// The Control word index of the winner's value (mqb::blocks::Control::out_value); CTRL_OUTV in the CMake block.
inline constexpr unsigned kCtrlOutValue = 20;

namespace batch_row {
// The row table's words as the kernels index it: the BROW_DEFINES line of src/kernels/CMakeLists.txt. The host
// struct is mqb::blocks::BatchRow (mqb/blocks/batch_rows.h); src/model/qwen38/record.cc static_asserts the
// two together and tests/mqb/blocks/batch_rows_test.cc repeats the values.
inline constexpr unsigned kWords = 8;    // BROW_WORDS: one row's stride
inline constexpr unsigned kPos = 0;      // BROW_POS
inline constexpr unsigned kKvBase = 1;   // BROW_KVB
inline constexpr unsigned kSrc = 2;      // BROW_SRC
inline constexpr unsigned kDst = 3;      // BROW_DST
inline constexpr unsigned kSlot = 4;     // BROW_SLOT
inline constexpr unsigned kPend = 5;     // BROW_PEND: the run's sequence's pending count | parity << 8
inline constexpr unsigned kShift = 7;    // BROW_SHIFT: the _MR builds' rotary offset (BatchRow::shift)
}  // namespace batch_row

}  // namespace kernels
