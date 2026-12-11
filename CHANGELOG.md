# Changelog

## 0.1.1

A fix release. The two rules (no critic call without a signal, no critic from the
same maker as the author) are unchanged; this release closes gaps in how model
names are read and tightens a few edges.

### Model names

* A trademark or similar sign next to a name (`Llama` followed by the trademark
  sign, `Gemma`, `Claude`, `Qwen` written the same way) is now read as a
  separator. Before, it was turned into the letters "TM" and glued onto the name,
  so the name was refused as unknown.
* A maker word with a capital inside it is now seen when it is glued to the next
  word: `DeepSeekV3.1`, `DeepSeekR1`, `DeepSeekCoder`, `QwQ`, `ChatGLM`. Before,
  `Qwen3-8B-DeepSeekV3.1-Distill` was taken as a single-maker name.
* A dotted capital I (U+0130), as in a Turkish-style `GEMINI`, no longer leaves a
  combining mark behind after lowercasing, which had hidden the maker.
* An invisible character used where a person would put a separator
  (`llama3`, a zero-width space, `qwen3-x`) is now read both ways: deleted, as
  before, and as a separator. A maker found by either reading counts, so that
  name is now refused as naming two makers. A name is still placed by the deleted
  reading only.
* More names are placed, each confirmed on the maker's own page (the README lists
  the pages): `gpt-image`, `gpt-realtime`, `codex-mini`, `text-embedding-3`,
  `whisper-1`, `davinci-002`, `babbage-002` and `text-davinci-003` (OpenAI);
  `codegemma`, `medgemma` and `txgemma` (Google); `open-mistral-7b`,
  `open-mistral-nemo`, `open-mixtral-8x7b`, `open-mixtral-8x22b`,
  `open-codestral-mamba` and `mathstral` (Mistral); `command`, `command-light`,
  `command-nightly` (whole names only) and `c4ai-command-a` (Cohere);
  `moonshot-v1` (Moonshot). A name that cannot be confirmed that way is still
  unknown.
* A model name, a lineage key or a lineage base longer than 512 characters now
  raises `ValueError` with a clear message. Very long names used to be slow.
* Two lineage keys that read as the same model after cleaning (`Tune` and
  `tune:v2`) now raise `ValueError`. Before, the later one silently won.
* Two redundant parts of the OpenAI name patterns were removed. They changed no
  result; the tests compare the old and the new patterns on every string up to a
  fixed length over a small alphabet.

### Critics and the loop

* `OllamaCritic` now follows a redirect only to the same scheme, host and port.
  A redirect to another host, another port or another scheme (for example
  `ftp://`) raises `urllib.error.HTTPError`. The draft was never sent on a
  redirect; this stops the server from steering the request elsewhere.
* **Behaviour change:** `OllamaCritic` now builds its own opener on every call.
  The proxy environment variables are read at each call, not once per process,
  and **an opener installed with `urllib.request.install_opener` is no longer
  consulted** (0.1.0 used it, because it called `urllib.request.urlopen`). If you
  relied on an installed opener, for example
  `install_opener(build_opener(ProxyHandler({})))` to keep a local server off
  `http_proxy`, the request now goes through the environment proxy. Two ways to
  keep a local host off a proxy: set `no_proxy` to the exact host string
  (`no_proxy=127.0.0.1`; `localhost` does not cover `127.0.0.1`), or pass the
  new `handlers=[urllib.request.ProxyHandler({})]`.
* New keyword `handlers` on `OllamaCritic`: a list or tuple of `urllib.request`
  handler instances, added to the default ones. Handlers are trusted code you
  supply: an `HTTPRedirectHandler` or a handler with an `http_error_301`, `_302`,
  `_303`, `_307` or `_308` method raises `ValueError`, and a non-handler raises
  `TypeError`, but the library cannot check what a handler does (a `ProxyHandler`
  sends the request to its proxy; a handler can rewrite the URL or add
  credentials). With no extra handlers the same-origin check applies to every
  redirect.
* An `HTTPError` that escapes `OllamaCritic.critique` (a refused redirect, an
  error status) is now a copy that holds the first 64 KiB of the server's body in
  memory, with the connection to the server closed (same code, message, headers
  and URL; `read()` returns the error text, as in 0.1.0). Close it when you are
  done, as with any `HTTPError`. Before, the connection was left to the garbage
  collector, which warns under `python -W error` on Python 3.14.
* The `reasons` of a custom critic are normalized by the loop: a single string is
  one reason (before, one per letter), `None` is no reason (before, an error),
  bytes and a mapping count as one reason, and any other iterable is read item by
  item.

### Tests

* New tests for each change above, including every Unicode format character as
  the only separator, the exact names reported for this release, and redirect
  tests that use stand-in servers started on `127.0.0.1`.
* Tests for the new `handlers` keyword and the kept error text, and tests for
  edge letters of the camel-case rule, currency symbols that NFKC spells out,
  glued mention-only words and how far a word may reach across boundaries.
* The test suite now runs without warnings under `python -W error`, including
  Python 3.14.
* Tests for four parts of the name cleaning and camel-case rules that no test
  covered before: the removal of enclosing marks, a camel-case boundary after a
  digit, a boundary before an all-capitals word, and the camel-case scan reading
  the cleaned name.

### Other

* The cited pages that now redirect (Anthropic, Mistral, Alibaba Cloud and
  Microsoft Phi) are cited at their final addresses.
* The package metadata lists Python 3.13, which the tests now run on.
* `VerifierLoop.run` documents the `ValueError` and `TypeError` it can raise.
* The README says that a capital after a capital does not start a new word
  (`QwenZLlama`), and that a local alias spelled like a table name (`command`) is
  placed as that maker.
* `command-light-nightly` is listed with the other Cohere names in the README.

## 0.1.0

First public release.
