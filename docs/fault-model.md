# Single stuck-at fault model, version 1

This experiment uses two-valued, zero-delay combinational logic. Each simulation
contains exactly one signal location permanently forced to 0 or 1. A pattern
detects a fault if at least one primary output differs from the fault-free output.

## Fault universe

1. Every primary input and gate output has a **stem** site (`stem:<signal>`).
   Forcing a stem changes the value seen by all receivers, including an output
   port on that signal. A primary-output gate is already counted as a gate output.
2. Count receivers as individual gate-input pins plus primary-output ports.
   Repeated uses of a signal at two pins count as two receivers.
3. When a signal has more than one receiver, add a separate **branch** site for
   each receiver: `pin:<gate-output>:<zero-based-pin>` for a gate input, or
   `output:<signal>` for an output port. A branch fault affects only its receiver;
   the driving signal and other receivers keep their normal values.
4. When there is only one receiver, its branch is equivalent to the stem and no
   additional branch site is introduced. Unused primary inputs still have stems.
5. Every site has two faults, with IDs `<site>/sa0` and `<site>/sa1`. No equivalence
   or dominance collapsing is applied to this defined universe. No faults are
   dropped because another pattern detected them. Undetected faults remain in
   the denominator; lack of detection does not prove a fault is untestable.

Stems follow primary-input then dependency-ordered gate-output order. Gate-input
branches follow gate order and pin order; output branches follow declaration
order. Faults at each site list stuck-at-0 before stuck-at-1. Stable string IDs,
rather than list positions, are the portable identities.

| Circuit | Stem sites | Branch sites | Uncollapsed faults |
| --- | ---: | ---: | ---: |
| c17 | 11 | 6 | 34 |
| c432 | 196 | 236 | 864 |

These are counts for this explicit model, not gate counts or published collapsed
fault counts. Coverage is the number of distinct detected fault IDs divided by
the entire declared fault universe.

## Validation and label contract

- Preserve the original benchmark files and verify their recorded SHA-256 hashes.
- Check c17 on all 32 input patterns against an independent Verilog implementation.
- Check c432 on a separate seeded reference sample against the same Verilog tool.
  This checks the sampled patterns, not all 2^36 input combinations.
- Generate Verilog directly from the raw BENCH text using a separate parser and
  native Verilog gate operators. Do not use Python simulation results as expected
  outputs. Compare fault-free and every single-fault output, not only counts.
- Use a hand-checkable fanout example to distinguish stem and branch behavior,
  including a primary-output branch and repeated gate-input pins.
- Independently check all eight input patterns of the synthetic
  `tests/fixtures/gates_and_branches.bench` circuit, which exercises every
  supported primitive plus those special branch cases.
- Retain every candidate, even duplicates and candidates detecting zero faults.
  Each candidate receives its full detected-fault set and total detection count.
- The pilot is a diagnostic dataset, with no trained model or rare-fault labels.
  Rarity requires a separate, independently sampled reference population later.

Independent tool agreement provides evidence of correctness under this model;
it does not establish physical timing behavior or equivalence to a tool using a
different fault universe. Sequential, bridging, transition-delay, and multiple
simultaneous faults remain outside the project scope.
