# grounded-critic

A small Python library for the "critique" step of a propose, critique, revise
loop. It lets a language-model critic run only when something deterministic
flagged the draft, and only when the critic comes from a different model family
than the model that wrote the draft. Both rules are enforced in code, not left
to convention. Standard library only (Python 3.10+).

**What it does.** You give it a draft, the name of the model that wrote it, and
a list of signals from your own deterministic checks (a validator that failed, a
test result, a grounding check). If no signal fired, the draft is accepted and
no model is called. If one fired, the library checks that the critic's model
family differs from the proposer's, and only then asks the critic to decide
`accept`, `revise` or `reject`. The answer comes back as an immutable verdict.

**What it does not do.** It does not call a model to write or rewrite the draft:
it has no "revise" step of its own, and the verdict tells your code whether a
revision is warranted. It does not judge whether a draft is good when no signal
fired (see the first limit below). It does not make a critic correct, and it
cannot tell what a model was really trained from. It changes nothing: the draft
is never edited, blocked or sent by this library.

**What it touches.** No file, unless you call `record_verdict` or `run_shadow`,
which append one line to the path you give them (see "Shadow mode" for what a
line holds and the file mode). No environment variable of its own (but see the
proxy note below). No network, except through the critic you choose:
`OllamaCritic` sends one JSON request to the `base_url` you give it (default
`http://localhost:11434`) carrying the model name, one user message that holds
the instructions, the signal messages, the draft and, when you pass one, the
`trajectory_summary`, plus `stream`, `format` and `options.temperature`, and
nothing else (unless you pass your own `handlers`, see the proxy note below);
`CallableCritic` sends whatever your function sends.

## The two invariants

1. **No ungrounded critique.** `VerifierLoop.run` collects the signals first. With
   zero signals it returns `accept` with `grounded=False`, makes no family check
   and makes no critic call. A model critiquing a draft with no external evidence
   is treated as decorative, so the code does not let it happen. With one or more
   signals the critic is called, and the verdict carries `grounded=True`.
2. **No same-family judging.** Before every critic call, `assert_independent`
   resolves both model names to a family and raises `SameFamilyError` if they are
   the same. A family here is a maker: one label covers all of a maker's model
   lines (`google` for Gemini and Gemma, `openai` for the GPT models, the
   o-series and gpt-oss). It fails closed: if either family cannot be
   determined, for example an un-catalogued fine-tune, or a name that mentions
   two different makers, it raises `UnknownFamilyError`, because "cannot tell"
   must never pass as "independent". Both errors are raised before the critic
   sees the draft. Fine-tunes resolve through a lineage you declare (tag to base
   model).

Three smaller rules go with them. A critic answer that is not valid JSON, is not an
object, or names an unknown decision becomes `revise`, never `accept`. The
`reasons` of a custom critic are normalized by the loop: one string is one reason
(not one per letter), `None` is no reason, bytes and a mapping count as one
reason, and any other iterable is read item by item, each item through `str`. The
shadow recorder only appends JSON lines and changes nothing. One convention is
not enforced: for a multi-step output, `run` takes a `trajectory_summary`
parameter and passes whatever text you give it to the critic. It does not check
that the text is a summary or how long it is, so condensing a trajectory (rather
than passing every step) is your job.

## Install

Until the package is published on PyPI, install it from GitHub or from a
checkout:

```bash
pip install git+https://github.com/plerity/grounded-critic
# or, from a checkout:
pip install .
```

Requires Python 3.10 or newer. No runtime dependencies. The GitHub workflow in
this repository runs the tests on Python 3.10, 3.11 and 3.12.

## Usage

This block is run by the test suite (`tests/test_readme.py`), and the output
shown below it is checked against what it prints.

```python
from grounded_critic import CallableCritic, StaticSignalProvider, VerifierLoop, signals_from_checks


def ask_model(prompt: str) -> str:
    # Replace this with a call to your SDK; it must return the model's text.
    return '{"decision": "revise", "reasons": ["the date is not in ISO 8601 format"]}'


loop = VerifierLoop(critic=CallableCritic("gemma3:27b", ask_model))

# Your own deterministic check ran and found a problem.
checks = {"blocking": [{"code": "bad_date", "message": "date is not ISO 8601"}], "warnings": []}
flagged = loop.run(
    "Invoice due 12/31/2026",
    path_kind="high_stakes",
    proposer_model="llama3.1:8b",
    signal_provider=StaticSignalProvider(tuple(signals_from_checks(checks, source="invoice_validator"))),
)
print(flagged.decision, flagged.grounded, flagged.critic_model)

# The same check found nothing: accepted, and no model was called.
clean = loop.run(
    "Invoice due 2026-12-31",
    path_kind="high_stakes",
    proposer_model="llama3.1:8b",
    signal_provider=StaticSignalProvider(()),
)
print(clean.decision, clean.grounded, clean.critic_model)
```

```text
revise True gemma3:27b
accept False None
```

`examples/basic.py` is a longer runnable example (a JSON-schema-like check, a
canned critic, and a same-family refusal). Run it from a checkout with
`PYTHONPATH=src python examples/basic.py`; the test suite runs it too.

### The family check

```python
from grounded_critic import SameFamilyError, UnknownFamilyError, assert_independent, model_family

print(model_family("qwq:32b"), model_family("Mixtral:8x7b"), model_family("o4-mini"))

assert_independent("qwen3:8b", "gemma3:27b")  # different makers: returns None

try:
    assert_independent("gemini-2.5-pro", "gemma3:27b")  # one maker, two model lines
except SameFamilyError:
    print("refused: same maker")

try:
    assert_independent("acme-support-v3", "gemma3:27b")  # a private fine-tune tag
except UnknownFamilyError:
    print("refused: unknown family")

try:
    assert_independent("deepseek-r1:7b-qwen-distill-q4_K_M", "qwen2.5:7b")  # the tag says two makers
except UnknownFamilyError:
    print("refused: two makers in one name")

# Declare what the models were tuned from, and the check can answer.
lineage = {"acme-support-v3": "Qwen/Qwen2.5-7B-Instruct", "deepseek-r1-distill-qwen-7b": "qwen"}
assert_independent("acme-support-v3", "gemma3:27b", lineage=lineage)
print(model_family("acme-support-v3", lineage=lineage), model_family("deepseek-r1-distill-qwen-7b", lineage=lineage))
```

```text
alibaba mistral openai
refused: same maker
refused: unknown family
refused: two makers in one name
alibaba alibaba
```

`lineage` is passed per call (and to `VerifierLoop.run(..., lineage=...)`), or
registered once for the process with `register_lineage({...})`. The module reads
no file. A declared lineage is followed before the name table, so a declaration
overrides a misleading name, and it is trusted as given. Its values may be a
base model id or a label: the maker labels (`alibaba`, `google`, `meta`, ...) and
the older words for a model line (`qwen`, `gemma`, `llama`, `claude`, `gpt-oss`)
all map through the same table, so `assert_independent("qwen", ...)` works. A
key ignores the `:tag` (`deepseek-r1` covers every `deepseek-r1:<tag>`), so two
keys that read as the same model once cleaned (`Tune` and `tune:v2`) raise
`ValueError` instead of one silently replacing the other. A
lineage that loops back on itself, or runs over 8 declared hops, raises
`ValueError`, not a `FamilyIndependenceError`.

The labels are `openai`, `google`, `anthropic`, `meta`, `alibaba`, `mistral`,
`deepseek`, `nvidia`, `zhipu`, `microsoft`, `ibm`, `ai2`, `cohere` and
`moonshot` (the contents of `KNOWN_FAMILIES`).

A name that itself mentions two different makers, in the name or in its `:tag`,
such as `deepseek-r1-distill-qwen-7b`, `llama-3.1-nemotron-70b-instruct` or
`deepseek-r1:7b-qwen-distill-q4_K_M`, is refused with `UnknownFamilyError` (the
message names both makers) until you declare its lineage. A token starts after
any character that is not a letter or a digit (in any script): `-`, `_`, `.`,
`:`, a space, a tab, `+`, `,`, parentheses, a non-breaking hyphen, an en dash and
so on. A token counts when it starts with a known family name at a name
boundary: `distill-qwen` counts, `qwenlike` does not, and `gemma-gemini-x`
mentions only one maker, so it is not ambiguous. Two kinds of token also count as
a mention without placing the name: a maker word from the label list above
(`qwen3-openai-tune` mentions two makers), the OpenAI forms `gpt`, `chatgpt` and
glued `gpt4`, `gpt4o`, `gpt35` anywhere in a name (`llama-3-8b-chatgpt-distill`),
and any token that ends in `gemma` (`acmegemma` and variants the table does not
know), which counts as Google. A name that begins with one of these is still
unknown (`meta-foo`, `acmegemma:7b`, `gpt4-x-alpaca`), and a word that only
contains a family name (`dolphin`, `kayak`, `gptq`) is not a mention. A second
scan also splits camel case, so `DistillQwen` and `DistilQwen2.5` mention Qwen
while the lowercase spelling `distillqwen` is one word and does not. A capital
that follows another capital does not start a new word, so the Llama in
`QwenZLlama` is not seen; declare the lineage of such a name. That scan
also reads a maker word that has a capital inside it (`DeepSeek`, `QwQ`,
`ChatGLM`) as ending at a later boundary, so `Qwen3-8B-DeepSeekV3.1-Distill` and
`llama3-DistillQwQ` mention two makers. The name decides the family; the tag is
only searched for a second maker. A model alias of your own that is spelled
exactly like a name in the table (for example `command`, which is Cohere's) is
placed as that maker even though it is your tag; declare its lineage if it is
something else.

Before any of this, a name is normalized with Unicode NFKC, and its combining
marks are removed (also after lowercasing, because a dotted capital I lowercases
to `i` plus a combining mark), so full-width and mathematical-alphabet spellings
(full-width `qwen`) are seen. A symbol that NFKC would spell out as several
characters, such as the trademark sign (U+2122, which becomes `TM`), is read as a
separator, so `Llama` + trademark sign + ` 3.1` reads as `llama`, then `3.1`; a symbol that
NFKC turns into one letter (a circled `q`) is that letter. Invisible format
characters (a zero-width space, a soft hyphen, a bidi mark and the like) are read
both ways, and a maker found by either reading counts: deleted, so `qw` +
U+200B + `en` is `qwen`; and as a separator, so `llama3` + U+200B + `qwen3` is two
words that name two makers. Only the deleted reading places a name. A combining
accent that NFKC composes with its
letter (`e` plus a combining acute becomes the letter e-acute) makes a different
letter and is not undone. A model name, a lineage key or a lineage base longer
than 512 characters raises `ValueError` instead of being read.
**Look-alike letters from another script are not handled:** a
Cyrillic or Greek letter standing in for a Latin one (`qw`, a Cyrillic small ie, `n`)
is a different letter, NFKC does not map it, and the guard has no table of
confusable characters, so such a spelling hides its maker. The same holds for
characters that look like separators but are letters or digits (a modifier letter
or a superscript digit): they glue words together. Names are not expected to be
adversarial; this is a guard against mistakes and ordinary spellings.

### Using Ollama, or any other model

```python
from grounded_critic import OllamaCritic, VerifierLoop

critic = OllamaCritic("gemma3:27b", base_url="http://localhost:11434", timeout_s=120.0)
loop = VerifierLoop(critic=critic)
```

`OllamaCritic` uses `urllib.request` and posts to `<base_url>/api/chat`. It
accepts only `http` and `https` base URLs, and refuses one with credentials, a
query or a fragment. The request body holds the model name, one user message (the
instructions, the signal messages, the draft and, when you pass one, the
`trajectory_summary`), `"stream": false`, `"format": "json"` and
`options.temperature`; by default no credential is sent and nothing else is
added (a handler you pass can add anything, see below). The
response is read up to 4 MiB; a longer one raises `ValueError`. A connection
error, a timeout or an HTTP error status propagates as the exception that
`urllib` (or `http.client`, for a malformed response or a bad port) raises,
because no critic ran.

`timeout_s` (default 120, at most one day, finite) is the socket timeout `urllib`
applies to each blocking operation: connecting, sending, each receive; it does
not cover name resolution. It is not a deadline for the whole call, so a server
that keeps sending slowly can run past it, up to the 4 MiB limit. A redirect is
followed only when it leads to the same scheme, host and port as the request (a
redirect to another host, another port or another scheme such as `ftp://` raises
`urllib.error.HTTPError`), and then with a request that carries no body (a `307`
or `308` is raised as an error), so with no extra `handlers` the draft goes to
`base_url` only.

An `HTTPError` that leaves `critique` (a refused redirect, an error status) keeps
the server's error text: the first 64 KiB of the body are read and the connection
is closed, and the error you get carries them in an in-memory `fp`, so `read()`
returns them. As with any `HTTPError`, close it (`error.close()`, or a `with`
block) when you are done.

**Proxy note:** `urllib.request` honours the standard `<scheme>_proxy`
environment variables (such as `http_proxy`) when they are set, as the
[Python documentation](https://docs.python.org/3/library/urllib.request.html)
describes. `OllamaCritic` builds its own opener on every `critique` call, so it
reads them at each call. **It does not use an opener installed with
`urllib.request.install_opener`** (0.1.0 did; 0.1.1 does not), so an installed
opener that kept a local server off the proxy no longer does. A request to a local
server can therefore be sent through a proxy, and the draft with it, unless one of
these keeps the host off the proxy. Either set `no_proxy` to the exact host string
you use (`no_proxy=127.0.0.1` for `http://127.0.0.1:11434`; `no_proxy=localhost`
does not cover `127.0.0.1`), or pass handlers to the critic:

```python no-run
import urllib.request

from grounded_critic import OllamaCritic

critic = OllamaCritic("gemma3:27b", handlers=[urllib.request.ProxyHandler({})])  # no proxy at all
```

`handlers` takes a list or tuple of `urllib.request` handler instances (a custom
CA context, an authentication handler). They are added to the default ones and
replace a default of the same kind; the same objects are used for every call.
**Handlers are trusted code that you supply.** The library refuses the obvious
ways to take over redirects, an `HTTPRedirectHandler` or a handler with an
`http_error_301`, `_302`, `_303`, `_307` or `_308` method (`ValueError`), and
anything that is not a handler instance (`TypeError`). It does not and cannot
check what a handler does: a `ProxyHandler` sends the request to its proxy, a
handler can rewrite the URL or add headers or credentials, and an
`HTTPErrorProcessor` can follow redirects itself. With no extra handlers the
same-origin check applies to every redirect; with handlers, what is sent where is
up to them. For any other provider, wrap its SDK call:
`CallableCritic("<model name>", lambda prompt: sdk_complete(prompt))`. The
`model` string is what the family check sees, so it must name the model that
actually answers.

### Shadow mode

Shadow mode runs the loop and records what it would have decided, and nothing
else happens. Use it to compare the verifier's verdicts with what happened to
the drafts before you let it affect anything.

```python no-run
from grounded_critic import run_shadow

verdict = run_shadow(
    loop,
    draft,
    path_kind="high_stakes",
    proposer_model="llama3.1:8b",
    signal_provider=provider,
    log_path="shadow/verdicts.jsonl",  # explicit; there is no default path
    record_id="draft-123",
)
```

`record_verdict(verdict, path=..., record_id=..., extra=...)` appends one JSON
line and creates missing parent directories. **What a line holds:** a UTC
`recorded_at`, your `record_id`, and the verdict's fields: the decision,
`grounded`, each signal's source, severity, code and message, the reasons, the
budget multiplier, the path kind, the proposer and critic model names,
`trajectory_summarized`, the critic's raw response when there is one, and any
`extra` keys you pass. **The draft itself is not written**, but signal messages,
the critic's reasons and its raw response can quote it, so treat the file as
holding fragments of your drafts. **File mode:** a file the recorder creates gets
mode `0o600` (owner only, minus anything the umask removes) on systems that
honour modes; directories it creates get the default mode; an existing file keeps
its mode. A symbolic link at the path is followed: the line goes to the link's
target.

**`run_shadow` swallows every `Exception` on purpose**: shadow mode observes a
pipeline and must not be able to break it. A same-family refusal or a critic
timeout inside `run_shadow` therefore produces a warning in the log and a return
value of `None`, not an exception. The warning names the stage and the exception
type only. Neither the exception message nor a traceback is logged at any level,
because they can carry URLs or parts of the draft. Call `VerifierLoop.run`
directly when you want a refusal to be loud. `KeyboardInterrupt` and `SystemExit`
are not swallowed.

### Budget

`BudgetPolicy` maps a path kind (any string you choose) to a cost multiplier that
the verdict reports. Kinds in `high_stakes_paths` (default `{"high_stakes"}`) get
`high_stakes_multiplier` (default 3.0); every other kind gets
`routine_multiplier` (default 1.0). Both must be finite and greater than zero.
A full propose, critique, revise pass is at least three model calls in sequence,
and the later calls wait for the earlier ones, so it costs several times one
call and its latency does not parallelize. The multiplier is information for
your own rate limiter or cost accounting; the loop never throttles anything. The
defaults are planning figures, not measurements: set your own.

## Limits

* **No signal does not mean the draft is good.** `decision="accept"` with
  `grounded=False` means nothing was examined, because no external evidence
  suggested a problem. It does not mean the draft was checked and found fine.
  What the signals can catch is exactly what your deterministic checks can catch.
* **The family table is a heuristic over names.** `family.py` holds an ordered
  table of name prefixes, written on 2026-12-09 and extended on 2026-12-10, and a name is placed by its
  prefix at a word boundary (`phish` is not `phi`; `llamafile` is not `llama`).
  A model released since, or a name the table does not list, is unknown, and an
  unknown name raises. A name can also be misleading: a fine-tune whose tag
  begins with another maker's model name is placed by that name unless you
  declare its lineage. The families it knows are in `KNOWN_FAMILIES`.
  A name that starts with `gpt` is taken as OpenAI's only in OpenAI's own form,
  `gpt-` plus a version (`gpt-4o`, `gpt-4.1`, `gpt-6.2-sol`, `chatgpt-4o-latest`).
  Community models that merely start with those letters (`gpt4-x-alpaca`,
  `gpt2-mini`, `gpt-4chan`, `gpt4all`) are unknown. GPT-2 is OpenAI's, but
  written `gpt2` it is unknown too, which is the safe answer: nobody uses it as a
  judge. Any other `gpt-<number>` name is taken as OpenAI's.
* **Labels follow the lineage the name states, not the account that published
  it.** `nvidia/Qwen3.6-35B-A3B-NVFP4` is NVIDIA's quantization of a Qwen model
  and is labelled `alibaba`; `nvidia/Llama3-ChatQA-1.5-8B` is a Llama fine-tune
  and is labelled `meta`. A republished or tuned model keeps the style of the
  model it came from, so a maker named only in the `org/` part of a hub id is
  neither the label nor scanned for a second maker.
* **Where the maker labels were checked.** On 2026-12-09 (the names added in
  0.1.1: 2026-12-10), each label was
  checked against a page of the maker, or of its model project, that presents the
  model line: OpenAI
  ([gpt-oss](https://openai.com/index/introducing-gpt-oss/),
  [o3 and o4-mini](https://openai.com/index/introducing-o3-and-o4-mini/),
  [gpt-audio](https://developers.openai.com/api/docs/models/gpt-audio); added in
  0.1.1, all on OpenAI's [model list](https://developers.openai.com/api/docs/models/all)
  and each id's own page under `developers.openai.com/api/docs/models/`:
  `gpt-image`, `gpt-realtime`, `codex-mini`, `text-embedding-3`, `whisper-1`,
  `davinci-002` and `babbage-002`, and `text-davinci-003` on its
  [deprecations page](https://developers.openai.com/api/docs/deprecations)),
  Google DeepMind ([Gemma](https://deepmind.google/models/gemma/),
  [Gemini](https://deepmind.google/models/gemini/);
  [CodeGemma](https://deepmind.google/models/gemma/codegemma/),
  [MedGemma](https://deepmind.google/models/gemma/medgemma/) and
  [TxGemma](https://deepmind.google/models/gemma/txgemma/), added in 0.1.1; the Gemma variants on its
  [model list](https://gemma.ai/models/): ShieldGemma, FunctionGemma,
  [EmbeddingGemma](https://gemma.ai/models/embeddinggemma/),
  [PaliGemma](https://gemma.ai/models/paligemma/); CellGemma, DolphinGemma,
  TranslateGemma and T5Gemma on the full version of the DeepMind Gemma page,
  which a shorter version of the same address omits),
  Anthropic ([Claude models](https://platform.claude.com/docs/en/models/overview),
  "developed by Anthropic"), Meta
  ([Llama 3.1](https://ai.meta.com/blog/meta-llama-3-1/),
  [Code Llama](https://ai.meta.com/blog/code-llama-large-language-model-coding/)),
  Alibaba Cloud ([Qwen](https://www.alibabacloud.com/en/solutions/generative-ai/qwen?_p_lc=1);
  QwQ from the Qwen team's [blog](https://qwenlm.github.io/blog/qwq-32b/),
  [QVQ](https://qwenlm.github.io/blog/qvq-72b-preview/)),
  [Mistral](https://docs.mistral.ai/models)
  (Magistral, Ministral, Codestral, Devstral, Pixtral, Voxtral; added in 0.1.1, from the
  same page: `open-mistral-7b`, `open-mistral-nemo`, `open-mixtral-8x7b`,
  `open-mixtral-8x22b`, `open-codestral-mamba` and Mathstral),
  [DeepSeek](https://api-docs.deepseek.com/),
  NVIDIA ([Nemotron](https://www.nvidia.com/en-us/ai-data-science/foundation-models/nemotron/);
  the `NVIDIA-Nemotron-` naming on its
  [Hugging Face page](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16)),
  Z.ai ([GLM](https://docs.z.ai/guides/llm/glm-4.5); its
  [Hugging Face organisation](https://huggingface.co/zai-org) reads "Zhipu AI
  (Z.ai)" and hosts [ChatGLM](https://huggingface.co/zai-org/chatglm3-6b)),
  [Microsoft](https://azure.microsoft.com/en-us/products/ai-foundry/models/phi) (Phi),
  [IBM](https://www.ibm.com/granite) (Granite), Ai2 ([Olmo](https://allenai.org/olmo),
  [Molmo](https://allenai.org/blog/molmo)), Cohere
  ([Command R](https://docs.cohere.com/docs/command-r),
  [Command A](https://docs.cohere.com/docs/command-a),
  [`c4ai-command-r`](https://huggingface.co/CohereLabs/c4ai-command-r-plus) on
  its Hugging Face organisation, [Aya](https://cohere.com/research/aya); added in
  0.1.1: [`c4ai-command-a`](https://huggingface.co/CohereLabs/c4ai-command-a-03-2025),
  "built by Cohere", and the whole names `command`, `command-light`,
  `command-nightly` and `command-light-nightly` on Cohere's [model list](https://docs.cohere.com/docs/models)) and
  Moonshot AI ([Kimi K2](https://github.com/MoonshotAI/Kimi-K2), "created by
  Moonshot AI"; added in 0.1.1: `moonshot-v1` on its
  [model list](https://platform.kimi.ai/docs/models.md)).
  **Left out because the maker could not be confirmed from such a page:** Grok
  (xAI's old company address now leads to another company's site, and no page
  reached states that xAI makes it). Other names that fit
  the same pattern are simply not listed (for example Janus, Orca,
  Mamba-Codestral, `whisper-large-v3`): they are unknown. The guard
  refuses every unknown name until you declare a lineage, which costs one line.
  An unknown Gemma variant is unknown only as the first token of a name; later
  in a name it still counts as a Google mention (see above), and `model_family`
  never returns a family label for a name it could not place (it returns the
  name, with `unknown:` in front when the name is itself a label).
  The check confirms who presents each model line, not how any model was trained.
* **Names that carry two makers are refused; names that hide one are not
  caught.** A name that mentions two different makers, in the name or in its
  `:tag`, such as `deepseek-r1-distill-qwen-7b`,
  `llama-3.1-nemotron-70b-instruct` or the Ollama tag
  `deepseek-r1:7b-qwen-distill-q4_K_M`, resolves to unknown, and
  `assert_independent` raises `UnknownFamilyError` naming both makers, until you
  declare a lineage. That catches names that SAY both lineages. It cannot catch a
  model distilled from one family into another's architecture whose name and tag
  mention only one: on Ollama's [deepseek-r1
  page](https://ollama.com/library/deepseek-r1) the smaller sizes are the
  DeepSeek-R1-Distill models of Qwen and Llama, yet the plain tag
  `deepseek-r1:7b` says only `deepseek`, so it is taken at its word. For those
  tags declare the lineage yourself, for example
  `lineage={"deepseek-r1": "qwen"}` (a key ignores the tag, so this covers every
  size, including the full 671b model that is not a distill). The same holds
  for the Ollama alias `nemotron:70b`: its [library
  page](https://ollama.com/library/nemotron) describes it as Llama-3.1-Nemotron-70B-Instruct
  customized by NVIDIA, i.e. a Llama 3.1 fine-tune, yet the name and tag say only
  `nemotron`, so it is labelled `nvidia` and `assert_independent("nemotron:70b",
  "llama3.1:70b")` passes. Declare `lineage={"nemotron": "meta"}` (the key covers
  the alias only: `nemotron-mini` and `nemotron-3-nano` are other names and stay
  `nvidia`). A name like `acme-reasoner-7b` says neither maker and is unknown
  anyway. Only the name and tag are read, never the model or its card.
* **Declared lineage is trusted.** A wrong entry in `lineage` gives a wrong
  answer, and nothing can detect that.
* **The table is maker-level on purpose.** All of one maker's model lines share
  a label: `o1`, `o3`, the GPT models and gpt-oss are all `openai`; Gemini,
  Gemma and EmbeddingGemma are all `google`; Llama and Code Llama are `meta`. A
  maker's lines can share training data, tooling, evaluation habits and house
  style, and the guard cannot see which of them do, so it refuses the whole
  maker rather than guess. This is a design choice, not a finding: the sources
  under "Related work" do not measure same-maker pairs, and a false refusal
  costs you a different critic or a lineage entry, while a false pass defeats the
  guard. There is no switch for a narrower rule: a pair that shares a maker needs
  a critic from another maker.
* **Provider-qualified ids are not parsed.** A name such as
  `provider.model-name-v1:0` is unknown unless you declare it.
* **Cross-family judging reduces self-preference bias; it does not remove bias.**
  A critic from another family has its own preferences and its own errors. The
  sources under "Related work" describe the self-preference effect; none of them
  measures it for your pair of models.
* **The critic's quality is the critic model's.** The library enforces who may
  critique and when, not how well. A well-formed `accept` from a weak critic is
  taken as given. The draft is untrusted text placed in the critic's prompt and
  can try to instruct the critic; the library does not defend against that.
  Fenced JSON (a Markdown code block around the object) is not unwrapped and is
  read as invalid, which becomes `revise`.
* **Shadow mode records only.** It never changes, blocks or sends a draft, and it
  swallows its own errors, so a missing line in the log can mean a failure that
  was only logged as a warning. The recorder does not lock the file; several
  processes appending to one path are not coordinated.
* **The lineage registry is process-global state.** `register_lineage` is a
  convenience for applications; a library should pass `lineage=` instead.
* **Tested on Linux only**, with Python 3.10, 3.11, 3.12, 3.13 and 3.14.
  `mypy --strict --python-version 3.10` passes on `src/` and `examples/`.
  The workflow in this repository runs 3.10, 3.11 and 3.12 from the source tree
  (`PYTHONPATH=src`) with only pytest installed: it does not build the package
  and does not run mypy. The source distribution carries its tests and example,
  and its tests pass when unpacked.

## Related work

Projects and papers that deal with nearby problems. This list was compiled on
2026-12-09 from web searches and by reading each project's README or abstract.
The projects were read, not run, and each project's own page is the authority on
what it does. It is not complete.

* **Self-preference bias.** [LLM Evaluators Recognize and Favor Their Own
  Generations](https://arxiv.org/abs/2404.13076) (arXiv 2404.13076; also in the
  NeurIPS 2024 proceedings). Its abstract describes self-preference as "an LLM
  evaluator scores its own outputs higher than others' while human annotators
  consider them of equal quality", and reports "a linear correlation between
  self-recognition capability and the strength of self-preference bias". It
  studies a model judging its own outputs, not a model family; this library's
  family rule is a broader, name-based extension of that concern, and is a design
  choice, not something that paper establishes.
* **A deterministic layer above a model judge.** [LLM-as-a-Judge Is Not an
  Oracle: Why Self-Improving Agents Need Deterministic
  Guardrails](https://arxiv.org/abs/2609.02246) (arXiv 2609.02246). Its abstract
  argues that "the judge should be demoted from oracle to advisor: its verdict
  becomes one input among several, and every change is gated instead by a
  deterministic verification layer the judge cannot override". It concerns
  prompt-optimization loops of self-improving agents and describes a larger
  system; `grounded-critic` is a small library that applies a related idea at one
  point, by letting deterministic signals decide whether a critic runs at all.
* **[vahit19/verdict-gate](https://github.com/vahit19/verdict-gate)** (MIT).
  Reports a study of judge self-preference on public shopping answers, and
  states two rules that it says "can be checked in code": no family judges a
  comparison that contains its own answer, and judges see claims rather than
  prose. In its own study two of three judges favored their own family and the
  third did not, and its write-up says that a third-family judge "has its own
  taste". It also provides tools to certify a confidence threshold for
  machine-settled verdicts and to audit them afterwards. It evaluates and audits
  judges and verdicts; `grounded-critic` is an in-process gate in front of one
  critic call and does not estimate accuracy or certify anything. Its results
  were not reproduced for this list.
* **[siben-t/llm-eval-harness](https://github.com/siben-t/llm-eval-harness)**
  (MIT). A rubric-driven offline evaluation harness: deterministic checks, A/B
  model comparison, a human-review queue, and validation of a judge against hand
  labels, with a judge audit covering position bias and self-preference. It works
  on saved responses; `grounded-critic` runs inline, one draft at a time, and
  audits no judge.

## Development

```bash
pip install -e '.[test]'
python -m pytest tests/
```

The tests reach no machine outside the one they run on: a fixture in
`tests/conftest.py` makes every socket connection fail, and the transport tests
replace `urllib.request.OpenerDirector.open` with a recording fake, so the request
URL, payload and timeout are asserted without a server. The redirect tests talk to
stand-in servers that they start on `127.0.0.1` themselves, under a second fixture
that allows connections to `127.0.0.1` and to nothing else. A test imports the
package in a fresh interpreter and checks that no third-party module is loaded. Every `python` block in this README (except the
two marked `no-run`) and `examples/basic.py` are executed by the tests, and the
output printed under a block is compared with what it prints. Model names such as
`gemma3:27b` are used only as strings; no model is called.

## How this was written

This code was written with AI coding assistants (Claude Code) under a person's
direction. Before each release, separate AI review passes read every file and
try to break it, and a person approves the release.

## Issues and pull requests

Bug reports are welcome. Please do not paste a real draft or a private model
name; a made-up one that shows the same behaviour is enough (see
[`SECURITY.md`](https://github.com/plerity/grounded-critic/blob/main/SECURITY.md)).
There is no promise of support or of a reply time.

## License

Apache License 2.0 — see
[`LICENSE`](https://github.com/plerity/grounded-critic/blob/main/LICENSE) and
[`NOTICE`](https://github.com/plerity/grounded-critic/blob/main/NOTICE).
"Plerity" is a name of Plerity, Inc.; the license does not grant use of it, and
no trademark license is granted.
