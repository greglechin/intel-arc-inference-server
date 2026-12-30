# The vision sidecar: encoding files in a process of its own

A model that reads images or sound has a tower: the layers that turn a file into rows of the prompt. `b70-serve` holds the
towers itself, or leaves them to a second program, `b70-visiond`, and reaches it over one Unix socket. Both run the same
flow over the same code (`src/mqb/media_tower/`), so a file has the same rows whichever process encodes it. This document is the
process model, the protocol between the two, and what each failure looks like from the other side.

## Why a second process

Three things follow from the separation, none of them available in-process:

- **The text process never holds a tower's weights.** The sidecar reads them from the snapshot itself. The memory
  plan still keeps the towers' bytes free on one of the server's cards ([below](#the-memory-plan)).
- **The sidecar can sit on a different card.** Level Zero enumerates devices per process, so
  `b70-visiond --device N` picks a card in its own view of the machine, independently of the text
  process's device. The driver's `ZE_AFFINITY_MASK` filters and renumbers that view: a launcher that
  starts both processes gives each one its own. The handshake carries the sidecar's device name,
  index and memory, and the text process logs them at startup.
- **A crash is a refused request, not a dead server.** If the sidecar dies, text-only serving is
  untouched - a request without files never consults it. An owned daemon is replaced with its
  original arguments on the next request with a file; an external daemon is restarted by its launcher.
  The request that observes the broken stream can fail, and the next one reconnects. The daemon ends
  itself when a tower fails for a reason that is not the file's, a lost card first of all, so a
  broken daemon is replaced and not asked again.

## Running it

```
b70-serve <model> --vision on --vision-sidecar on        # the server starts and owns the daemon
b70-visiond --socket /run/iais/vision.sock --model <release> [--device N] [--max-pixels N] [--min-pixels N]
b70-serve <model> --vision on --vision-sidecar /run/iais/vision.sock   # or connect to a daemon someone else started
```

The sidecar serves every model that has a tower: `b70-visiond` finds the model of the release it is given as `b70-serve`
does, and loads each tower the release holds.

`--vision-sidecar` requires `--vision on` or `--vision RELEASE`; the combination with `--vision off` is
refused before anything loads. For an external daemon, match the effective pixel bounds, not just the
flag names. With the server default `--vision-max-pixels 4194304`, start the daemon with
`--max-pixels 4194304` and the same `--min-pixels` setting; other bounds are refused at the greeting.
The owned `on` path passes the server's values automatically.

`--vision-sidecar on` runs the `b70-visiond` beside the `b70-serve` binary on a socket of the
server's own (in `b70-visiond-<uid>/` under `$XDG_RUNTIME_DIR`, or under `/tmp` when that is not
set: a directory only this user can enter, so even the path is out of other users' reach), after
`--vision` chose the release and before the model loads, so a daemon that cannot seat names itself in
seconds; the greeting line names the card the daemon holds. With `--vision on` the daemon is started with that same
release as its `--model` and the same `--max-pixels`/`--min-pixels`, so both ends size the same
files. The daemon is the server's child: it takes the server's stdout/stderr and dies with it
(SIGTERM, waited for with a deadline, SIGKILL when the signal is ignored, its socket file removed).
A server that ends without stopping it - a crash, SIGKILL, a lost card - takes it along through the
daemon's lifeline: a pipe whose write end only the server holds. The kernel closes that end with the
server, and the daemon removes its socket file and ends at once, during an encode too; one that is
still loading its tower ends when the load is done.
A `--vision-sidecar PATH` daemon is nobody's child:
`b70-serve` greets it or refuses to start naming the socket, and leaves it running when the server
stops - restarting it is the launcher's job, and so are its `--model` and pixel bounds, which must
match the server's effective flags. If an owned child exits, the next request with a file reaps it, starts
a replacement with the original arguments, and greets the replacement before encoding. An already
active request can fail; subsequent requests use the replacement.

The daemon the server starts takes the card the memory plan keeps free for it, counted as the server counts its cards:
it inherits the server's environment, `ZE_AFFINITY_MASK` with it, so `ZE_AFFINITY_MASK=1 b70-serve ...` keeps both on the
second card. `--vision-device N` names another one and drops the mask from the daemon's environment: N counts every card
of the machine, a card outside the server's mask included. `media_process_test` pins both.

`--device` counts the cards in the daemon's own process (default 0); an index past the visible count
is refused at startup, naming the count: `--device 5: GPU index 5 out of range (1 GPUs)`.
The daemon prints one startup line naming the socket and the card it holds. A daemon is never a service for other
users' processes: it sets its socket file to `0600` before it starts answering, so only the user
who started it can connect.

Two daemons on one socket path are a configuration error: the first holds the path and the second
refuses at startup, naming the socket it could not take - and a refusal never unlinks a pathname
it did not bind, so the live daemon keeps every client that connects from then on. A socket file
left by a dead daemon is replaced at bind; a probe that cannot prove the path dead - a socket
whose permissions deny the asking - is refused by name, never replaced.

### The memory plan

The plan puts the towers on the card with the most memory left beside the model's least share and keeps their weights and
scratch free there, wherever the daemon sits. The figure comes from the checkpoint alone and is what the daemon allocates.
A daemon the server starts takes that card. With `--vision-device N` or an external daemon on a card the server does not
use, the plan's card has a slightly smaller KV cache than it could; on another card the server also uses, the towers take
memory there that the plan has given to the model, and either process can run out.

## The protocol

One blocking `AF_UNIX` `SOCK_STREAM` per client. The daemon accepts several clients with `poll` and
serves each stream on its own worker; the flow behind them prepares files side by side, lets them into the tower, and
never waits for a socket, so a slow peer cannot hold up another client. The client keeps a small lazy pool of connections.
Each connection carries one ordered round trip at a time, while overlapping requests use different connections; separate
server processes have separate pools. Every lazy-pool greeting must match the first one's protocol, device, memory and
files. A replacement of a daemon that ended must offer the same files; its device and memory may be others. A failed stream
closes the client's other idle streams so they cannot be reused after a fault. The daemon listens
before its towers are loaded and greets after, so the client waits up to 60 s for a hello; nothing
bounds the wait for an encode, which has its turn behind other files.
Every frame is a 16-byte header (magic `BV1`, kind, flags, sequence, payload length - all
little-endian) and a payload. Control payloads are JSON; body payloads are raw bytes. A payload past
1 GiB is refused by the receiver before it allocates: the rows of a 1080p image are 8 to 36 MB. The client receives
`kBodyRes` directly into the rows the request holds.

| kind | direction | payload |
|---|---|---|
| `kHelloReq` | client -> | `{protocol}` |
| `kHelloRes` | <- daemon | `{protocol, device: {index, name, vram_bytes}, files: [{kind, name, width, most_rows, bounds: {least, most}, identity}]}` |
| `kLookupReq` | client -> | `{kind, key}`: the key of a file (the sha256 of what was sent and the bounds); no body follows |
| `kLookupRes` | <- daemon | `{hit: false}`; a hit is `kEncodeRes` plus `kBodyRes` under the lookup's sequence |
| `kEncodeReq` | client -> | `{kind, format, rate, channels, samples}`; the file follows in a `kBodyReq` frame of the same sequence |
| `kBodyReq` | client -> | the file as the request sent it (JPEG, PNG, WAV ...), or decoded sound as fp32 samples |
| `kEncodeRes` | <- daemon | `{digest, grid: [t, h, w], width, prepare_s, tower_s}`, or `{error, no_memory?}` naming why this file was refused |
| `kBodyRes` | <- daemon | the rows, bf16 `[t * h * w][width]`, little-endian |
| `kPing` / `kPong` | both ways | empty; liveness, answered with the request's sequence |
| `kBye` | client -> | hang up; the daemon keeps listening |

The server reads a file's header itself, so it knows the file's rows before anything crosses the socket, and keeps the rows
it got: a file crosses the socket once while they are kept. What it does not have it asks for by key. A miss is complete
at `kLookupRes`; the client then sends the file with a fresh sequence.

The handshake's `protocol` is 2 and each end refuses the other's number if it differs - the daemon
answers such a greeting with `{error}` alone and serves nothing on that connection - so a version
mismatch fails at the greeting, before a file travels. `files` says what the daemon encodes: a kind of file (`image`,
`audio`), its tower's name and row width, the bounds and the most rows of a file, and `identity`, which names the tower's
files and the processor's settings. The server refuses a daemon that differs from its own release in any of them, at the
start and when a daemon is replaced. `prepare_s` and `tower_s` are the seconds the daemon spent on decoding and preparing
the file and on the tower's run, both 0 where its rows were kept.

The `digest` is what the tower saw - the grid and the prepared input - the same value in either process, so the prefix
cache finds a file's rows again whichever process encoded it.

A refusal (`{error}`) is one file's and keeps the connection: the request gets a 400 with the daemon's
words, or a 503 when `no_memory` says the daemon's host has no memory for the file now. Any other failure ends the
daemon. A protocol fault - bad magic, a
truncated frame, a body length mismatch, a kind out of range - drops only that connection, so
unread bytes cannot become the next request's header. The daemon says so on its log and keeps
serving other clients.

## Failure semantics

| event | text process | sidecar |
|---|---|---|
| sidecar not up at startup | `--vision-sidecar on`: it is started and greeted here; a PATH is greeted or refused - starting that daemon first is the launcher's | - |
| sidecar dies mid-run | text requests are untouched; the request observing the loss can fail, and the next one with a file reconnects | an owned daemon is respawned with its original arguments; an external daemon is launcher-managed |
| server ends without stopping the daemon (crash, SIGKILL, lost card) | - | an owned daemon ends with its lifeline; an external daemon stays |
| a tower fails (a lost card, a driver error, a run past its bound) | the request fails; the next one with a file reconnects | logs the reason and ends; replaced as one that died |
| file refused (undecodable, past the bounds) | the request fails (400) with the daemon's own words | the connection and the cache stay intact |
| no host memory for the file | the request gets a 503 | the connection and the cache stay intact |
| protocol fault on one connection | that client reconnects | logged, dropped; other clients unaffected |

`media_daemon_test`, `media_process_test` and `media_remote_test` run the daemon over a small made-up model on a driver
without cards: the round trips byte for byte, the rules of starting and replacing it, and a server's start that encodes
through it.
