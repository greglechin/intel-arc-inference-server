#pragma once
// Our W8A8 exports of the d1 models (d1-w8a8.safetensors, format `b70-d1-w8a8` version 1): `layers.<i>.<linear>.w8` int8
// [Kq / 4][Np][4] - VNNI-4 words of W R_K's int8, one slab over all Np columns - and `.ws` fp32 [Np], the column scales; Kq
// and Np are K and N rounded up to 1024. The file's header names the bf16 checkpoint it is quantised from.
#include <string>

#include "model/d1/lfm3.h"

namespace model::d1 {

struct Int8Source {
  const char* model;         // model::Lfm3Desc::name
  const char* export_repo;   // the Hugging Face repo that holds the file
  const char* repo;          // the checkpoint quantised
  const char* revision;      // and its commit
};
inline constexpr const char* kInt8File = "d1-w8a8.safetensors";
inline constexpr Int8Source kInt8Sources[] = {
    {"d1-Omni-2B", "urakozz/d1-Omni-2B-W8A8-AutoRound", "LiquidAI/d1-Omni-2B", "a0b7ef8eb06a45718a171cf08ac774a5d34432b8"},
    {"d1-2B", "urakozz/d1-2B-W8A8-AutoRound", "LiquidAI/d1-2B", "8d1a2371d74692795ed438fef5c425f2978c80f0"},
};
const Int8Source& int8_source(const model::Lfm3Desc& d);
// Throws where the file at `path` is no such export, or not of `d`'s model: its format, version, layer types and source
// checkpoint (repo and revision).
void check_int8_export(const std::string& path, const model::Lfm3Desc& d);

}  // namespace model::d1
