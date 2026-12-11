# target_small_f2_exr2: target_small_f2_roomy with the line `exr 2`

The same files as [target_small_f2_roomy](../target_small_f2_roomy/README.md) (its policy.txt,
KL.bin, layout.txt and own_choices.req), with one more optional line in policy.txt, directly
behind `xl 5`: `exr 2`.

- `exr 1`: each routed expert's weights fill whole rows of W: the expert index takes no column bits
  ([docs/format/11-5-weights-in-the-table.md](../../../docs/format/11-5-weights-in-the-table.md)).
- `exr 2`: the same layout, and each request's claims on the routed experts cover only the
  experts that its tokens route to, a set S that the request's layer segments send unmasked
  ([docs/chunked-sessions-design.md](../../../docs/chunked-sessions-design.md), 3.1).

The layout file is the roomy kit's: the line adds no array. Run it like the others:
`examples/run_target_example.sh target_small_f2_exr2 <new work folder>` (with `BUILD` set to a
folder whose cp_commit, cp_prove and cp_verify were built from this tree).
