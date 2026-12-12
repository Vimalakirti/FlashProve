# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Writes the N chunk requests of a test session (docs/chunked-sessions-design.md, 3.3.1) from the
integer model's own first choices, on the kit's synthetic weights.

Under the line lP chunk k of a session attends to every earlier chunk, so the tokens that meet the
exact-match policy depend on the chunks before it. integer_model evaluates the session as one
sequence of up to 2^lP + T positions. Chunk 0 is the given request; its covered tokens must be the
model's first choices (else this script stops). Chunk j > 0 starts with the token after chunk j - 1
(its y), then holds the model's first choice after each token; its request covers positions 1 ..
T - 1 and y (r = 0, e = T). A chunk proved and accepted is then also a test that the prover's
attention over the prefix computes what integer_model computes.

    python3 -I session_requests.py <policy.txt> <chunk 0 request> <output folder> <N>

Needs torch (integrations/vllm/integer_model/tests/requirements.txt). Writes <j>.req for j < N and
prints one line per chunk.
"""

import os
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "integrations" / "vllm" / "integer_model"))

from integer_model import IntegerModel, Parameters  # noqa: E402
from integer_model.block_weights import BlockWeights  # noqa: E402


def main() -> int:
    if len(sys.argv) != 5:
        print("usage: python3 -I session_requests.py <policy.txt> <chunk 0 request> <output folder> <N>")
        return 2
    policy, first, out, n = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
    p = Parameters.read(policy)
    T = p.T
    if not p.lP:
        print("session_requests.py: the parameter file has no line lP: every chunk is a window of its own")
        return 2
    if n < 1 or (n - 1) * T > 1 << p.lP:
        print(f"session_requests.py: a session under lP {p.lP} holds 1 .. {(1 << p.lP) // T + 1} chunks")
        return 2
    words = struct.unpack(f"<{T + 2}I", first.read_bytes())
    tokens, (r, e) = list(words[:T]), words[T:]
    model = IntegerModel(p, BlockWeights(p, "cpu", blocks="synthetic"), "cpu")
    seq = model.new_sequence()
    choice = model.extend(seq, tokens).tolist()
    for t in range(r + 1, min(e, T)):
        if tokens[t] != choice[t - 1]:
            print(f"session_requests.py: chunk 0, position {t}: token {tokens[t]}, but the model's first choice is {choice[t - 1]}")
            return 1
    out.mkdir(mode=0o700, exist_ok=True)
    chunks = [(tokens, r, e)]
    y = choice[T - 1]
    for _ in range(1, n):
        own = [y]
        for _ in range(T):
            nxt = model.extend(seq, [own[-1]]).tolist()[0]
            own.append(nxt)
        y = own.pop()  # the token after the chunk: its y
        chunks.append((own, 0, T))
    for j, (toks, rj, ej) in enumerate(chunks):
        fd = os.open(out / f"{j}.req", os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_CLOEXEC, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(struct.pack(f"<{T + 2}I", *toks, rj, ej))
        print(f"chunk {j}: positions {j * T} .. {j * T + T - 1}, r {rj}, e {ej}, first tokens {toks[:4]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
