#include "mqb/blocks/expert_layer.h"

namespace mqb::blocks {

void ExpertLayer::step(const ExpertStep& s, const ExpertRouter& router, Recorder& to, const Finish& finish) {
  const ExpertWeights& w = s.weights;
  const ExpertFormat& form = *w.format;
  const experts::Host::Channel& cpu = s.cpu;
  const bool planned = s.rows.order == ExpertRows::Order::Planned, on_cpu = s.rows.cpu;
  const auto split_of = [&](ArgList& a) { a.num64(cpu.mlo).num64(cpu.msz).ptr(cpu.dec); };   // which experts the CPU takes

  if (on_cpu) to.reset(cpu.done);
  ArgList r;
  r.ptr(router.logits);
  if (router.bias) r.ptr(router.bias);
  r.ptr(s.room.route);
  if (on_cpu) r.ptr(s.in).ptr(cpu.x).ptr(cpu.route);
  to.run(router.bind, r);
  if (on_cpu) to.signal(cpu.ready);
  if (s.between) s.between();
  form.before_up(s, to);

  const void* rows = s.room.route;
  if (planned) {
    ArgList p;
    p.ptr(rows).ptr(s.room.plan);
    if (s.cut) p.ptr(s.cut);
    if (on_cpu) split_of(p.ptr(w.table));
    to.run(form.bind(ExpertPart::Plan, s), p);
    rows = s.room.plan;
  }
  // A product over a plan takes a shared expert's matrix only where there is one.
  const bool shared = s.widths.shared || !planned;
  ArgList up;
  up.ptr(rows).ptr(s.in).ptr(w.first());
  if (shared) up.ptr(w.shared_up);
  up.ptr(s.room.inner);
  if (on_cpu && !planned) split_of(up);
  form.more_up(s, up);
  to.run(form.bind(ExpertPart::Up, s), up);
  form.before_down(s, to);
  if (on_cpu) to.wait(cpu.done);

  const bool parts = planned || s.sums;
  ArgList down;
  down.ptr(rows).ptr(s.room.inner);
  down.ptr(w.second(s.widths));
  if (shared) down.ptr(w.shared_down);
  down.ptr(parts ? s.room.parts : s.out);
  if (on_cpu && !planned) split_of(down), down.ptr(w.table);
  if (on_cpu) down.ptr(cpu.cpu_y);
  if (!parts) return finish(form.bind(ExpertPart::Down, s), down);
  to.run(form.bind(ExpertPart::Down, s), down);
  ArgList sum;
  sum.ptr(s.room.route).ptr(s.room.parts);
  if (s.sums) sum.ptr(s.sums->out).ptr(s.sums->in).ptr(s.sums->state).num(s.sums->spins).num(s.sums->rank);
  finish(form.bind(ExpertPart::Finish, s), sum);
}

bool ExpertLayer::chunk(ExpertChunk c, Recorder& to) {
  const ExpertFormat& form = *c.weights.format;
  if (c.part != ExpertChunk::Part::Second) {
    c.sort.record(to, c.routes, c.table, c.rows, c.table.tiles ? c.tiles() : 0, c.listed);
    to.stage(Recorder::Stage::Sorted);
    if (c.int8 && !c.in8_made && c.make_in8) c.in8 = c.make_in8(), c.in8_made = true;
    form.rows(c, to);
    to.stage(Recorder::Stage::Gathered);
  }
  if (c.ahead)
    if (const void* row = c.ahead->arrived(c.layer, to)) c.weights.table = row;
  if (form.products(c, to)) return true;
  to.stage(Recorder::Stage::Products);
  if (c.ahead) c.ahead->release(c.layer, to);
  return false;
}

}  // namespace mqb::blocks
