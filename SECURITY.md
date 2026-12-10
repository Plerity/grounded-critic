# Security

## Reporting a problem

Please report a suspected vulnerability privately, through this repository's
"Report a vulnerability" button (GitHub private vulnerability reporting), and
not in a public issue.

Never paste a real credential, a private model name or a real draft into an
issue, a pull request or a report. To show a failure, use a made-up model name
and a made-up draft, as this project's tests do.

## What this library does and does not protect

`grounded-critic` decides whether a language-model critic may run and whether
the critic's model family is different from the proposer's. It does not sanitize
the draft it shows to the critic: a draft is untrusted text, and a draft that
tries to instruct the critic can influence the critic's answer. A critic
response that cannot be parsed becomes "revise"; a well-formed "accept" is
taken as given. The model-family check is a heuristic over model names and over
the lineage you declare, and it cannot see a model's real training history. The
README's "Limits" section says more.

The library opens no network connection except through the critic you choose.
`OllamaCritic` sends one JSON request to the server named by its `base_url`
(`http` or `https` only, no credentials, query or fragment): the model name, one
user message holding the instructions, the signal messages, the draft and, when
you pass one, the `trajectory_summary`, plus `stream`, `format` and
`options.temperature`. It adds no credential, reads at most 4 MiB back, and its
timeout applies to each socket operation, not to the whole call. `urllib` honours
the standard `<scheme>_proxy` environment variables, so a request can pass
through a proxy you have configured.

`record_verdict` writes one file, the path you give it, and nothing else. Each
line holds the verdict (decision, signals with their messages, the critic's
reasons and raw response, model names, path kind) and the keys you pass as
`extra`; the draft itself is not written, but those fields can quote it. A file
the library creates gets mode `0o600`; an existing file keeps its mode.
`run_shadow` logs the exception type of a failure it swallows, never the
message or a traceback.

## Supported versions

The latest release.
