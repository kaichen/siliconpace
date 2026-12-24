#pragma once
#ifdef FLASH_MSL
typedef uint FlashU32;
typedef ulong FlashU64;
#else
#include <cstddef>
#include <cstdint>
using FlashU32 = uint32_t;
using FlashU64 = uint64_t;
#endif

struct Dispatch {
    FlashU32 rows, in_width, out_width, type;
    FlashU32 heads, kv_heads, head_dim, keys;
    FlashU32 origin, extent, input_time, input_freq;
    FlashU32 output_freq, channels, kernel_width, flags;
    FlashU64 weight_stride;
    FlashU64 weight_offset;
    float epsilon, theta, scale;
    FlashU32 pad;
};

struct DecodeState {
    FlashU32 position, next, emitted, decisions;
    FlashU32 stopped, limit, eos, prompt_size;
};
struct Seq { FlashU32 offset, length; };
struct TileRef { FlashU32 sequence, row; };
struct HeadItem { float score; FlashU32 id, invalid; };
enum { FullCrossPartialFloats=132 };

struct CacheSlot {
    FlashU64 key, value, cross_key, cross_value;
    FlashU32 frames, reserved;
};

#ifndef FLASH_MSL
static_assert(sizeof(Dispatch)==96);
static_assert(offsetof(Dispatch,weight_stride)==64);
static_assert(offsetof(Dispatch,epsilon)==80);
static_assert(sizeof(DecodeState)==32);
static_assert(sizeof(Seq)==8 && sizeof(TileRef)==8);
static_assert(sizeof(HeadItem)==12);
static_assert(sizeof(CacheSlot)==40);
#endif
