#pragma once
#include <cstddef>
#include <cstdint>
#include "l0/context.h"
#include "l0/error.h"

namespace l0 {
class Kernel;
class Event;
class Launches;

// immediate(): synchronous appends, used for uploads and tests. immediate_async():
// in-order submission with one host wait, used for prompt passes and overlap.
// regular(): recorded once, closed and replayed by Queue::execute for decode.
// regular_grouped(): a regular list without ZE_COMMAND_LIST_FLAG_IN_ORDER that still runs in order - a barrier ahead of
// every command - except inside a group (group()): the group's commands wait only for what came before it and run side
// by side, so launches that each fill part of the card overlap. A barrier also opens and closes the list, so it never
// overlaps the lists executed before or after it on the queue.
class CmdList {
 public:
  static CmdList immediate(Context& ctx, uint32_t ordinal = 0);
  static CmdList immediate_async(Context& ctx, uint32_t ordinal = 0, uint32_t index = 0);
  // An asynchronous immediate list that keeps its order as regular_grouped() does: a barrier ahead of every command
  // but inside a group(), whose commands run side by side.
  static CmdList immediate_async_grouped(Context& ctx);
  static CmdList regular(Context& ctx, uint32_t ordinal = 0);
  static CmdList regular_grouped(Context& ctx, uint32_t ordinal = 0);
  // An asynchronous in-order immediate list on the device's copy-only engine (the compute
  // ordinal on a device without one): its copies run beside the compute lists, and
  // host_synchronize() waits for every one appended so far. `nth`: on that one of the device's copy-only engines
  // (Context::copy_engines, counted around), so that two lists' copies need not wait for each other.
  static CmdList immediate_copy(Context& ctx, uint32_t nth = 0);
  ~CmdList();
  CmdList(CmdList&& o) noexcept;
  CmdList(const CmdList&) = delete("owns a Level Zero handle it destroys; move it");
  CmdList& operator=(const CmdList&) = delete("owns a Level Zero handle it destroys; move it");

  // `signal`, when given, is signalled once the copy (its last part) or the fill has ended.
  void copy(void* dst, const void* src, size_t bytes, ze_event_handle_t signal = nullptr);
  void fill(void* dst, uint32_t pattern, size_t bytes, ze_event_handle_t signal = nullptr);
  // Appends a launch with gx*gy*gz work-groups; the kernel's group size must
  // already be set (Kernel::group_size). `signal`, when given, is signalled by
  // the device at this kernel's completion and carries its timestamps; it
  // observes only - nothing in the list waits on it, so a profiled list runs
  // the same commands in the same order as an unprofiled one.
  void launch(Kernel& k, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1,
              Event* signal = nullptr);
  // From here on every launch without a `signal` of its own signals an event of `into`, which outlives the list and
  // holds what each launch was (null: none again).
  void profile(Launches* into) { launches_ = into; }
  // The event a profile gives a launch of `k` that its caller appends to handle() itself; null: none.
  Event* event_of(const Kernel& k);
  // The launches from here on belong to layer `l` of the model (Launches::kNone: to none): their label's first word.
  // Without a profile it does nothing.
  void layer(uint32_t l);
  // (pipeline parallel), the cross-device hand-off on regular lists:
  // barrier_signal appends a barrier that signals `e` once every earlier command of this
  // list has completed; wait_event makes every later command of this list wait until `e`
  // is signalled. `e` is a l0::SyncEvent's handle (an event in a pool both devices see).
  void barrier_signal(ze_event_handle_t e);
  void wait_event(ze_event_handle_t e);
  // resets `e` in list order (zeCommandListAppendEventReset) - an event the host signals and this
  // list waits on is reset by the list itself before the step that hands off to the host.
  void reset_event(ze_event_handle_t e);
  // regular_grouped(): the commands `fn` appends depend on none of each other, only on the commands before. In an in-order
  // list it only calls `fn`.
  template <class F>
  void group(F&& fn) {
    open_group();
    fn();
    close_group();
  }
  void open_group() {
    if (grouped_ && pending_) barrier();
    in_group_ = grouped_;
  }
  void close_group() { in_group_ = false; }
  // Ahead of a command its caller appends to handle() itself: it keeps the list's order as the functions here do.
  void before() { order(); }
  void close();
  void host_synchronize();
  // An immediate list's wait with a bound: true once every appended command completed, false when `timeout_ns`
  // passed first.
  bool host_synchronize(uint64_t timeout_ns);
  bool is_immediate() const { return immediate_; }
  ze_command_list_handle_t handle() const { return l_; }

 private:
  CmdList(ze_command_list_handle_t l, bool immediate, bool grouped = false)
      : l_(l), immediate_(immediate), grouped_(grouped), pending_(grouped) {}
  // regular_grouped(): the barrier ahead of the next command, outside a group
  void order() {
    if (!grouped_) return;
    if (pending_ && !in_group_) barrier();
    pending_ = true;
  }
  void barrier();
  ze_command_list_handle_t l_ = nullptr;
  Overdue overdue_;
  bool immediate_;
  bool grouped_ = false;
  bool in_group_ = false;
  bool pending_ = false;   // a command (or the list's start) since the last barrier
  Launches* launches_ = nullptr;   // a profile's
};
}  // namespace l0
