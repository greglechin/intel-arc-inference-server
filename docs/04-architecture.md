# Architecture

This page describes how the engine is built: the way of a request from the HTTP API to the cards, what each part on that
way does, what a model brings, how cards and requests are shared, the prefix cache, the server and the source tree. A
*card* is one GPU.

## Overview

`b70-serve` is one Linux process written in C++26. It loads a model from the local Hugging Face cache, plans the memory of
the cards, and serves OpenAI's and Anthropic's HTTP APIs. All GPU work goes through Level Zero, Intel's low-level GPU
runtime. The kernels, the programs that run on the card, are written in OpenCL C and compiled ahead of time with `ocloc`
for one card type, so a server starts without a compiler. There is no Python on the serving path.

The engine never downloads a model. `hf download <repo>` puts it in the Hugging Face cache, and the engine takes the repo
id or a snapshot directory. A missing snapshot is an error that names the path.

The engine is written once, and each model is a plug-in to it. The plug-in says what is particular to the model: its
shapes, the launches of its layers and where a conversation's state lies. Everything else, such as batching requests,
reading prompts, drafting, keeping conversations and moving data between cards, is shared. The models are described in
[03-models.md](03-models.md), and [21-adding-a-model.md](21-adding-a-model.md) says how a plug-in is written.

## The way of a request

Four words come up in every part:

- a **request** is one conversation turn being served: a prompt and the answer to it;
- a **token** is a piece of text as the model counts it, named by its **id**, a number;
- a **row** is one position of one request that the card computes. A step of eight requests is eight rows or more;
- a **list** is a Level Zero command list: kernel launches recorded once and submitted again at every step.

```mermaid
flowchart TD
    client([HTTP client]) --> server[server: APIs, chat templates, streaming]
    server --> scheduler[MQBScheduler: which request holds a place]
    scheduler --> andermatt[MQBAndermatt: what a round holds]
    andermatt --> caesar[XMXCaesar: reads prompts]
    andermatt --> spec[SpeculationEngine: drafts]
    andermatt --> engine[MQBEngine: runs the lists on the cards]
    caesar --> engine
    spec --> engine
    engine --> plugin[the model's plug-in]
    engine --> fiber[UbersMeerFiber: between the cards]
    engine --> memory[MQBMnemosyne: the chats]
```

### MQBServe

MQBServe (`src/mqb/serve/mqb_serve.cc`) is the start of `b70-serve`, the same for every model. It reads the checkpoint's
`config.json`, finds the model's plug-in in the registry (`src/model/registry.cc`), the list of the models a build
holds, and answers every flag the model has no use for. It then checks the cards, plans the memory of every copy of the
model before any weight is read, loads the copies and the drafter, and puts the HTTP server over them. A start that does
not fit is refused, naming why.

A **copy** is the model once, on one card or split over several. `--parallel replica` is two copies.

### MQBScheduler

MQBScheduler (`src/mqb/scheduler/mqb_scheduler.h`) decides which request holds a **place**, one of the slots for a request on a
copy. A request waits in a queue, is granted a place, has its prompt read and writes until it ends. When a place is
granted, the scheduler asks how much of the prompt the engine already holds, in the prefix cache or in the place's last
conversation. Each round it hands the requests of a copy to MQBAndermatt and passes on what each got. A request that is
cancelled leaves at the next round and never stalls the others.

The rules that depend on a request's text run inside the round, between the model's answer and what the request keeps:
the end-of-sequence token, stop strings, the length limit and the ids the server writes itself. What a request's state
holds afterwards is exactly the prompt and the ids it wrote.

With several copies each one steps on a thread of its own. A new request goes to the copy with a free place that holds
the longest start of it, else to the least busy one.

### MQBAndermatt

MQBAndermatt (`src/mqb/berghain`) batches the requests. A **round** is one turn of a copy's cards for every request on
it:

1. one call of the prompts that wait,
2. one draft pass, in which a drafter proposes tokens,
3. one verify step over all answers, in which the model computes the proposed rows and checks them,
4. what each request keeps of its rows.

It decides whose prompt rows are read, which requests get how many drafts, and which of the model's lists runs. It asks
the parts below it through a few plain interfaces (`src/mqb/berghain/parts.h`) and names no model.

- **Drafts go where they buy the most.** One plan covers all requests of a round: each proposed token has a probability,
  each list a time, and the plan is the one that promises the most tokens for its time. A request's speed, averaged over
  its last rounds, never falls below a share of what it would be without drafts beside the same requests; the model's
  settings name the share (`choices.plain_share`).
- **The times** start from the model's settings file and follow the server's own measurements. Under `--deterministic`
  the settings' times alone are used, so a round's plan does not depend on the machine's timing.
- **Copies of earlier text** are one more source of drafts: where an answer repeats something the request has already
  said, the tokens that followed there are checked. It works beside a drafter and without one.
- **Prompts beside answers.** With no request writing, waiting prompts share the call and end together. Beside a writing
  request a call takes as many prompt rows as fit 200 ms, or more where a call that short would read the prompt at less
  than six tenths of the speed a whole call reads it. One decode round goes between two calls, and the oldest prompt has
  every second call.

A plan changes how fast tokens come and never which.

### XMXCaesar

XMXCaesar (`src/mqb/prefill`) reads prompts, with one walk for every model and number of cards. A prompt call takes the
next rows of one or more requests, cuts them into **chunks** of up to a few thousand rows, and runs the model's layers
over each chunk as a sequence of units, the model's commands for that chunk. Several chunks are in flight where the
model's settings say so: while one chunk's data crosses between the cards, another one computes. XMXCaesar finds the order
in which the units of the chunks in flight run. A model only states what is true of its units: how much each computes, how
many bytes cross behind it, which state it reads and leaves. From that one rule works out an order for any model, number of
chunks and number of cards, and keeps it for calls of the same shape. On the way XMXCaesar keeps
the state at **snapshot points**, the positions a later request may start from, hands a drafter the rows it needs, and
ends a call early when a new request is waiting and no answer depends on the call. A failed call marks its requests as
lost and leaves the others as they were.

### SpeculationEngine

A **drafter** is a small model, or a part of the large one, that proposes the next tokens. SpeculationEngine
(`src/mqb/speculation`) runs every drafter of every model: it loads and unloads it, keeps its memory per
conversation, drafts for several requests, on one card or several, feeds it the rows a step kept and the rows of a
prompt, and returns drafts with their probabilities. How many drafts a request gets is MQBAndermatt's decision.

Two things plug into it:

- a **kind** of drafter (`src/mqb/speculation/kinds`): the block drafters DFlash 2 and DSpine, which propose a block
  of tokens from the model's hidden rows; DSpark, a block drafter that is part of Inkling 2 Mini; and MTP, a head of
  the Qwen models that proposes one token a step;
- the model's **taps**, one per card: which hidden rows a drafter reads, and the model's embedding and output head.

Every draft, whichever drafter it comes from or the request's own text, is a **draft tree** (`src/mqb/draft_tree/`): ids with
the chance that each stands, best first, each behind the id it follows. A chain is a tree without branches. With branches
a step checks several ids at one position and keeps the longest path that stands. The model's settings say whether its
drafts branch (`choices.draft_trees`); where they do not, no list for trees is recorded and none of its memory is taken.

The model checks every draft in the verify step and keeps the tokens up to the first wrong one, so a drafter changes how
fast tokens come and never which. The drafters of each model and their limits are in
[17-running-models.md](17-running-models.md#speculative-decoding).

### MQBEngine

MQBEngine (`src/mqb/engine`) is what computes on the cards. It has two layers, neither of which knows a model:

- the **conductor** (`conductor.h`), one per copy: every submission, wait and failure. A step records each card's words,
  submits each card's lists as one submission, waits a bounded time per card and joins the cards' answers. A call that
  fails takes its requests' state; the other requests go on;
- the **card engine** (`card/card.h`), one per card: which lists a card records and when, the host's work before and
  after a step, what a request keeps, and a conversation's position, pages and bytes.

The model's lists are a table of data: how many rows each one computes, for how many requests, from which position, and
how its rows are dealt to the requests. MQBAndermatt picks a row of that table and the card engine runs exactly that
list. A list is recorded once, with its buffers and dispatch sizes fixed; per step the host writes the ids and
positions, and reads the new ids back.

`src/mqb/engine/copy.h` puts a whole copy together from a model's plug-in: the model's share on each card, the card
engines, the conductor and, on top of them, XMXCaesar and SpeculationEngine.

### UbersMeerFiber

UbersMeerFiber (`src/mqb/fiber/ubers_meer_fiber.h`) is everything that goes from card to card. A card writes straight into
another card's memory over PCIe, without the host.

- In a **prompt call** large blocks of rows cross on the cards' copy engines. UbersMeerFiber decides which rows each card
  computes and which it sends, records the copies, their waits and their signals, and no model waits for or copies another card's rows
  itself. Partial sums cross as bf16 rows, or as int8 rows with a scale per 64 columns where the prompt pass is lossy.
- In a **decode step** small amounts cross: one card's kernel writes into a **landing**, a small buffer in the other
  card's memory, and the reading kernel polls it.

Every crossing counts its rounds and every wait has a time limit, so a late or stale half fails the step instead of
giving a wrong result.

### MQBMnemosyne

MQBMnemosyne (`src/mqb/mnemosyne/mqb_mnemosyne.h`) keeps the conversations. The **KV cache** holds, for every past
position, the keys and values that attention reads; it is cut into **pages** of 2,048 positions. MQBMnemosyne owns the
page pool, each request's page table as the cards hold it, and the rules of a page's life. The card engine tells it how
rows of a page are zeroed, how rows are copied from one page to another and how a table entry is written, the same way
on one card and on several.

The folder `src/mqb/mnemosyne` holds the whole KV memory, and everything outside it includes that one header. Inside are
the page pool (`kv_pool.h`), its growth (`kv_elastic.h`) and the prefix cache with its host memory and disk tiers
(`prefix_cache.h`). A pool belongs to one copy of the model; the prefix cache belongs to the server. The header's second
half is the side of the conversations, one for all copies: it answers where a conversation lies (on a place of the
cards, in another conversation's pages on the same cards, in host memory, on disk), and one call gives a conversation's
place away, which first saves what the prefix cache still needs of its rows, then cuts or frees its pages.

- **A page** is free and zero, held by one request, or shared read-only by several requests with a common start.
- **A request takes** every page a call writes before the call, all of them or none. A shared page it is about to
  write is replaced by a page of its own with the rows below its position copied.
- **A page that goes back** is zeroed below the rows its request wrote before another request gets it.
- **A copy to host memory** (a snapshot, a session on its way to the prefix cache) keeps the rows it reads as they
  are until it has ended: a write there goes to another page, and a page that leaves its request meanwhile is handed
  out only after the copy.
- **In order.** A request gets the page behind its last one when that is free, else the start of the longest run of
  free pages. While its pages follow each other, its rows can be read without its page table, by the contiguous
  kernel binaries over the same bytes the paged ones read. One request alone in its pool is always in order, and its
  lists are the contiguous ones; with several requests the lists read the table.
- **A new request** needs free pages for its prompt and a page of output, less the pages of its start that a request
  on the cards already holds: those are mapped, and only the first write there takes a page. A request whose start
  turns out not to be shared waits once more and is then admitted on its whole count.
- **The figures** of the pool (pages, free pages, pages borrowed, pages a request holds) are published at every
  change, so `/v1/status` and the metrics read them without waiting for the card.

On Qwen4-35B-A3B and Qwen3.8-Flash-Next the pool grows into the memory of the expert cache when requests need more
context, and gives it back when they end. Experts that leave the card are served from host memory with the same results.
On Muse Glimmer 1.5 with `--prefill-backend l0` it grows into the memory of the bf16 weight copies the prompt pass keeps;
a weight without its copy is unpacked again for every chunk of a prompt, with the same results.

### The loader

The loader (`src/mqb/loader`) reads every model's weights. A plug-in states them as a table, a line a buffer: which tensors,
in which encoding, in which form on the card, which part on which card. The start's plan takes the bytes from the same
table, and `--weights-cache` keeps what the loader made ([13-loader.md](13-loader.md)).

### Experts in host memory

`src/mqb/experts` serves the experts of a mixture-of-experts model that do not fit the cards. It chooses which experts lie on
which card, reads the others ahead of a prompt's chunks, puts some of them into card memory that nobody uses at the
moment, and during a step has the CPU compute them or the card read them over PCIe. The launches of an expert layer are one
shared block (`src/mqb/blocks/expert_layer.h`), so a model that uses the block can use all of this. A model adds its router and
the form its experts are stored in. Qwen3.8-Flash-Next and Qwen4-35B-A3B keep experts in host memory; Inkling 2 Mini uses the
same block with all of them on the cards.

### Chat formats and towers

`src/mqb/chat` holds what every model's chat needs: tool calls, structured output, the repetition guard and the dialects
several models write ([11-tokenizer-and-chat-template.md](11-tokenizer-and-chat-template.md)). `src/mqb/media_tower` turns
pictures and sound into rows of a prompt: decoding, the walk through a tower's layers, the cache of encoded files, the
card a tower lies on, and the encoder in a process of its own ([20-vision-sidecar.md](20-vision-sidecar.md)).

## A model's plug-in

A model is a folder, `src/model/<model>/`, with its settings file and one object that implements `model::ModelFamily`
(`src/model/model_family.h`), and it is entered in the registry. The components ask it questions and get data back:

| The plug-in answers | Asked by |
|---|---|
| what the model is: name, sizes, trained context, drafters, prompt passes, KV cache forms, image and sound input, its own options | MQBServe and the programs |
| how much card memory a share takes, before anything is loaded | MQBServe, for the plan |
| its lists as a table: rows, requests, positions, the deal | MQBAndermatt, through MQBEngine |
| the launches of a list, recorded into a list it is handed | the card engine |
| which words the host writes before a step and reads after it | the card engine |
| where a conversation's state and KV rows lie, as pieces of memory | the card engine and MQBMnemosyne's copier |
| what keeping or dropping rows of a step needs | the card engine |
| the units of a prompt chunk | XMXCaesar |
| the taps, embedding and head a drafter reads | SpeculationEngine |
| its weights as a table of tensors | the loader |
| its chat format, or the name of a shared one | the server |
| its towers for pictures or sound | the media tower |
| routes of its own, if it does not write text | the server |

A plug-in holds no flow. It submits nothing, waits for nothing and holds no queue: steps, commits, drafts, prompt walks,
saves, restores, pages and rounds are written once, above it. A part that only some hardware situation needs, such as
experts or the n-gram table read from a drive while a list runs, sits behind the same questions.

Shared code does not ask which model it runs, which class it holds or how many cards there are; it asks the plug-in for
a value or a capability. A host test reads the source and fails on a model's name in a shared component. The other way round,
no plug-in and no drafter decides by the number of requests at once: how wide a prompt chunk is stands in the settings, which
lists there are in the list table, and how a request's pages are found is answered once for all models; a host test holds that
too.

The settings file beside the plug-in, `config.jsonc`, holds what the engine is measured to run best with for that model
([Settings files](#settings-files)).

## Shared blocks

A plug-in says which layers its model has. How one kind of layer is launched is written once, in `src/mqb/blocks`: a
block
takes the rows, the shapes, the weights as they lie on the card, the buffers and the list, and appends the launches. It
holds no flow and no model's name.

| Block | What it launches |
|---|---|
| `linear.h` | a linear layer, in a step of a few rows and in a prompt chunk |
| `attention.h` | gated attention: the writer of the cache, a step's read, a prompt's walk, the gate |
| `gated_delta.h` | the mixer of a gated delta-net layer |
| `experts.h` | a prompt chunk's rows through a layer's experts: the sort by expert and the products |
| `embedding.h` | the rows of the embedding |
| `best_ids.h`, `top_logits.h` | each row's best token, its best candidates for a sampler, how sure a draft is |
| `path_mover.h`, `row_moves.h` | the kept path of a draft tree, moved into order |
| `launch.h` | one launch: the binary, its work-group and grid, the arguments |

The sums of partial results between cards are `src/mqb/fiber/ubers_meer_sums.h`

## One card and several

The number of cards that share a copy is a setting, not another engine. A plug-in makes one **share** of the model per
card, the card's weights, buffers and request state, and tells it that it is card `r` of `N`. One conductor drives any
number of cards. One card is the case in which nothing crosses.

- **One card**: the whole model on one card.
- **Tensor parallel** (`tp`): each layer is split over two cards, with half the attention heads and half the MLP, or half
  of every expert, on each. After each split layer the cards add their halves by writing into each other's memory.
- **Replica**: a full copy of the model on each card with its own KV cache. A failure on one card fails only that card's
  requests.
- **Replica of pairs** (`replica-tp`): two tensor-parallel pairs on four cards.

What differs with the number of cards, such as which rows of a prompt chunk are split between them, stands in the model's
settings file under that number. A failed step's requests are computed again once, from the prefix cache or their prompt,
and go on after the ids they have already sent. What `--parallel auto` picks per model is in
[17-running-models.md](17-running-models.md#two-cards). Before any weight is read, the hardware check verifies the card
models, their number and the access between them ([01-hardware.md](01-hardware.md#two-and-four-cards)).

## One request and several

One request takes the same way as sixteen: it is a round with one request in it. A model may have lists that serve only a
single request, bound to that request's buffers, and they are further rows of its table, picked like any other. A copy
holds up to 8 requests per card, 16 at most.

The requests of a copy share one pool of KV cache pages, whatever `--max-num-seqs` is; with one request the pool is the
pages of its context. Each request has its own recurrent state and drafter memory, and may grow to the whole pool, up to
`--max-len`

- **Admission.** A request is admitted when a place is free and the pool covers its prompt plus a page. `max_tokens` is
  not reserved.
- **Idle conversations** keep their pages until a new request needs them. The one idle longest leaves the card first, and
  its next turn is restored from the prefix cache.
- **A full pool.** A running request that needs a page takes it from an idle conversation first, then from memory the
  model can lend. With none left, the newest request pauses, whether it writes or its prompt is still being read. Where
  that is the only one that writes, a prompt that came before it gives way once; after that the answer waits for it. The
  state and KV rows of the paused request are copied to the prefix cache's host memory as they are, and put back when
  pages free: a prompt is read on where it stood, and an answer's next id goes through the decode step, so the pause does
  not change it. Without room there a prompt is read on from its last snapshot, which the prefix cache holds until then.
  A request that is alone on the cards and gets no page ends with an error that names the full pool; `finish_reason`
  `length` always means the request's own limit
- **Shared starts.** Requests that begin with the same text share those pages, read-only, on every model. A request
  that writes into a shared page gets its own first.
- **Turns of prompts.** Beside a writing request, prompts that do not fit one call together are read in turn, the
  shortest first and at least every second call for the oldest. A prompt that has waited while as many rows of other
  prompts were read as its own prompt holds goes before the shorter ones. A waiting request the pool has no pages for
  lets those behind it start; once as many have started as there are places, no request behind it starts on its copy
  until it has, and a paused request comes back before it.

Requests do not affect each other's output ([19-reproducibility.md](19-reproducibility.md)).

## Two kinds of work

Reading a prompt and writing an answer use the card differently, and the engine has separate kernels for each
([12-kernels.md](12-kernels.md)).

| | Prompt pass (prefill) | Decode |
|---|---|---|
| Rows processed at once | thousands | 1, or 2 to 64 with speculative decoding and several requests |
| Bound by | matrix compute | memory bandwidth |
| Weights | reused by every row | read once per step |
| Arithmetic | the matrix engine (DPAS) over tiles | weights streamed from memory, dequantised as they are read |

Decode reads every active weight once per step, so memory bandwidth sets an upper bound on plain decode speed: bandwidth
divided by the bytes read per token. Checking several tokens in one step shares that read between them. Speculative
decoding and several requests at once both work this way.

### Decode

A decode step is recorded once into a list and replayed for every token. Buffer addresses, kernel arguments and dispatch
sizes are fixed when the list is recorded. The values that change per step (the positions and token ids) live in small
blocks of words in card memory that the kernels read. Per step the host writes them, submits the list, waits on a fence
and reads the new ids.

A kernel in a recorded list allocates nothing, waits for nothing on the host and keeps no state between replays, so a list
replayed twice from the same state gives the same bits. `tests/mqb/engine/replay_determinism_test` checks it.

### The prompt pass

A prompt is read in chunks as wide as the model's settings say, 2,048 to 16,384 tokens by the model, the pass, the requests
at once and the memory left (`--prefill-chunk` sets another width), on one asynchronous command list with
no host waits inside a chunk; a barrier keeps two launches in order. The int4 weights are converted to bf16 and
multiplied on the matrix engine; `--prefill-backend l0-int8` multiplies in int8 instead
([16-int8-prefill.md](16-int8-prefill.md)). Short chunks read the int4 weights directly.

## Prefix cache

An agentic session sends the same long prefix with every request: the system prompt, the tools, the conversation so far.
The prefix cache skips the part of a prompt the engine has already read.

| Tier | Holds | Flag |
|---|---|---|
| card | the sessions resident in the KV cache | |
| host RAM | KV blocks of 2,048 positions and snapshots of the recurrent state | `--prefix-cache-gb` (`auto`: up to 32 GiB) |
| disk | a copy of every entry of the RAM tier | `--prefix-cache-disk`, off by default |

A request that continues a resident session goes on from it. Otherwise the engine restores the deepest snapshot whose
token ids are a prefix of the prompt and reads only the rest. Entries are keyed by exact token ids. Attention layers can
be cut at any position; the recurrent state of the delta-net layers can not, so snapshots are taken at block ends, near
the end of every prompt, at the end of every request and, on every model but Muse Glimmer 1.5, at the end of a system
prompt and tools that a second chat brings, where the next chats with them start.

A full RAM tier first drops the earlier snapshots of its chats that nothing starts from, those unused for longest first:
a chat goes on from its last ones. Next it takes the rows of KV blocks whose session a card holds: such a chat goes on
from its snapshot's state on that card, and its rows are copied back to the RAM tier before the session leaves the card
for another chat. That copy (127 to 150 ms for 1.3 to 1.6 GB, a Qwen3.8-27B chat of 20,000 to 25,000 ids on one card)
runs beside the steps of the running requests, on one card and on two: the request that takes the chat's place asks
again at every round and starts when the copies that read the chat have ended, so the running answers do not stand
still for them. It keeps its turn meanwhile, and after half a second it takes the place whatever still runs. With no
request running, and on an engine of one request, the request waits for the copy itself. Then goes the snapshot just
before the last prompt's end, where a turn that rewrites its last message starts, and last the entries unused for
longest, KV blocks included. Until then the last two snapshots of every chat stay, and so do a snapshot where two
chats part and the one at the end of a shared system prompt.

The RAM tier is pinned in pieces of 2 GiB, and an entry's allocations each lie in a row inside one piece: a KV block's
rows, a snapshot's state, its head image where it keeps one (the prompt end's logits and first id) and the rows behind
its last block. A state is the same size with and without a head image, so the room a dropped snapshot leaves holds
the next one's. Where no free run is long enough for a new allocation although the tier's size allows it, the entry
that goes is the first in the order above whose room holds it: one entry for one allocation. The head images the
requests' prompt ends are written to count in the tier's size.

A chat that comes back to the cards is restored beside the steps as well: its state and its KV rows come from host
memory on a copy engine while the running requests step, and its request goes on to its prompt pass, or to its first id
where the whole prompt was restored, once they are there. Until then nobody reads or shares the pages they fill, the
store's entries they read stay where they are, and a cancelled request or a failed copy gives the place back clean: the
request is then read once more from the start. A restore that ends within 5 ms is waited for, so that the prompt is read
in the same step; with no request running every restore is.

Every copy of a chat between the cards and host memory, both ways, is made by one copier (`mqb::mnemosyne::MQBCopier`,
`src/mqb/mnemosyne/mqb_copier.h`) for every model and any number of cards. A model only describes where a chat's state and
KV rows lie on its cards and in the stored image, as pieces (a run of bytes, rows with a stride on the card and in the
image, or zeros); the copier owns the lists the copies run on, their order and their waits. Inside a prompt pass a
snapshot's rows run beside the next chunks, and a state the pass has copied aside first is held back from the pass
until its copy to host memory has read it. Rows that lie 4 GiB or more into their allocation go through a small
allocation on the card, a slice a copy.

When the machine runs short of memory the RAM tier gives its memory back in pieces, the entries used longest ago first,
and grows again later ([host memory](17-running-models.md#host-memory)).
`usage.prompt_tokens_details.cached_tokens` reports how much of a prompt was restored. Under `replica` both cards share one store.

The disk tier writes in the background and reads back through RAM, in the background too: a request whose chat lies in
files alone has its place on the cards and its pages while a thread reads them into host memory, the other requests step
and start meanwhile, and its restore from host memory begins behind the last file. A cancelled request leaves its place
at once. Where a file is missing or damaged the request goes to the next best restore point, which may be read from disk
in the same way. One request's files are read at a time: the next one's get their memory once that one has its rows on
the cards. Each entry is one file with a header (format version, token ids, sizes) and checksums over header and
payload; it is written under a temporary name, synced and renamed. Files live in a subdirectory named by a hash of
everything their bytes depend on: the model files, the KV cache form, the drafter, the prompt pass, the card layout and
the engine build. A file that fails a check is deleted and the prompt is read normally. Sizing and operation are in
[17-running-models.md](17-running-models.md#the-disk-tier).

## Server

The server provides OpenAI's chat completions and completions, Anthropic's Messages API, tokenisation, status and health
routes, and Prometheus metrics ([17-running-models.md](17-running-models.md)). A model may answer
on routes of its own (`src/model/routes.h`): it turns a request into rows to read and the rows into the answer, and the
server does the rest as for a chat request. d1-Omni-2B and d1-2B, which answer in one pass over the prompt, are served that
way ([d1-Omni-2B](17-running-models.md#d1-omni-2b)).

Tokenisation, chat templates, streaming and response parsing run on the host beside the card's work
([11-tokenizer-and-chat-template.md](11-tokenizer-and-chat-template.md)).

### Sampling

Greedy requests take the card's argmax. Sampled requests read the best candidates of a row from the card and are filtered
and drawn on the host, in this order:

1. `repetition_penalty` (over the prompt and the output; 1.0 is off)
2. `presence_penalty` and `frequency_penalty` (over the generated ids only, each in [-2, 2]; 0 is off)
3. `temperature`
4. `min_p` (in [0, 1]; 0 is off)
5. `top_k`, then `top_p`

A request without `temperature` takes the default, `temperature` 0 is greedy, and a value out of range is refused with
a 400. A request's penalties apply to every generated id. Defaults come from the model's `generation_config.json`, then
the presence penalty of the model's settings file for sampled chat requests, then `--override-generation-config`, then the request.
The server's own penalties do not count or penalise the ids inside a tool call.

## Source tree

```
src/
  mqb/                 the engine, the same for every model:
    serve/             MQBServe: the start, the copies, the memory plan
    scheduler/         MQBScheduler: the queue, the places, the sampler
    berghain/          MQBAndermatt: the rounds, the drafting plan, the prompts' turns
    engine/            MQBEngine: the conductor, the card engine, a copy of a model
    prefill/           XMXCaesar: the prompt pass
    speculation/       SpeculationEngine and the drafter kinds
    draft_tree/        the drafts of a request, as a tree
    fiber/             UbersMeerFiber: what crosses between the cards
    mnemosyne/         MQBMnemosyne: pages, the copier, the prefix cache
    blocks/            the launches of the layers that models share
    loader/            reads safetensors by a model's table, converts, cuts for the cards, uploads, the weights cache
    experts/           experts that do not fit the cards; experts/cpu/ computes them on the host
    chat/              chat formats: dialects, tool calls, structured output, the repetition guard
    media_tower/       image and sound decoding, the towers' walk, the encoder's process
  model/               the models: the plug-in interface, the settings, the registry, one folder a model
  kernels/             OpenCL C kernels, sorted by what they compute, and the tables of their binaries' names
    attention/         attention over the KV cache: a decode step, a list of rows, the prompt pass, the int8 cache
    sparse_attention/  block-sparse attention: the choice of blocks, a decode step, the prompt pass
    delta/             the delta-net layer
    linear/            the linears at every weight format and row count, the weights' conversion, the int8 rotation
    experts/           the routed experts
    residual/          what lies between the linears: residual sums, norms, activations, convolutions
    embedding/         the tokens' embeddings, n-gram embeddings included
    head/              the greedy token and the candidates of a sampled row
    drafter/           the drafters and the draft tree's moves
    cards/             the sums between two cards
    media/             the image towers and the sound encoder
    support/           measurement and start-up helpers
  l0/                  the Level Zero wrappers: context, memory, modules, command lists, events
  server/              HTTP, the API schemas, metrics, traces
  cli/                 b70-serve and b70-decode: flags, the checkpoint, the hardware check
  tokenizer/           BPE encoding and decoding, chat templates
  common/              JSON, reflection and small helpers
third_party/           cpp-httplib, nlohmann/json, minja, stb_image and dr_libs: header-only and pinned
tools/                 checkpoint tools, the CPU reference, benchmarks and probes
```

C++26's static reflection maps the models' `config.json` onto descriptors (`src/common/json_reflect.h`), the API requests
and responses onto structs (`src/server/json_struct.h`), and each binary's flags onto one struct that generates its parser
and `--help` (`src/cli/flags.h`).

### Settings files

Each model has one settings file, `src/model/<model>/config.jsonc`: what it runs on, what runs beside it, and what the engine
is measured to run best with for it, as opposed to what the checkpoint's own `config.json` says, what a flag sets or what
the start computes. The build reads the file at compile time and refuses one that is incomplete, wrong, or asks for more
than the model's plug-in takes. [21-adding-a-model.md](21-adding-a-model.md#the-settings-file) has every entry.

| Folder | Model |
|---|---|
| `muse15` | Muse Glimmer 1.5 |
| `qwen38` | Qwen3.8-27B |
| `qwen4` | Qwen4-35B-A3B |
| `flash_next` | Qwen3.8-Flash-Next, on the plug-in in `qwen4` |
| `inkling2` | Inkling 2 Mini |
| `mistral5` | Mistral 5 Nano |
| `d1` | d1-Omni-2B and d1-2B |

- **By split.** A value that depends on the number of cards stands under the split: the number of cards that share one
  copy of the model. A start is a split times a number of copies: `tp` is split 2, `replica` is two copies of split 1. A
  split never takes another split's value.
- **What a value rests on.** A measured choice carries a `source`: `measured` with the compute runtime's version, the
  card and the day, or `estimate` where no pair was timed. `model_settings_test` prints every value with its source.

`b70-serve` and `b70-decode` set the compression of the weights' card memory once from the model's file before the first
card allocation, the drafter's weights follow, and the start says which it is in a `card memory:` line. Everything a pass
writes keeps the driver's compression. The value is one for the process: each program serves one model.
