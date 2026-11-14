# Single stuck-at fault model, version 1

This experiment uses two-valued, zero-delay combinational logic. Each modeled
fault is exactly one signal location permanently forced to 0 or 1. A pattern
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

## Deductive implementation

`detect_faults(circuit, pattern)` now uses deductive fault-list propagation.
The fault universe and label definitions above are unchanged. The retained
`simulate_fault` helper explicitly evaluates one fault for inspection, while
`detect_faults_serial` preserves the original full per-fault loop as a reference.

First evaluate healthy logic once. For each signal s, keep a set L(s) of individual
faults that would invert its healthy value for this pattern. A list contains
alternative single faults, not a combination of simultaneous faults.

1. Initialize each primary input with its own activated stem fault: stuck-at-1
   when its healthy value is 0, or stuck-at-0 when it is 1.
2. At each receiving pin, copy the source signal's list and add that pin's
   activated branch fault if the declared universe includes it. Keep different
   branches separate, even when they share the same source signal.
3. Propagate lists through the gate using the rules below.
4. Add the gate output's activated stem fault to its propagated list.
5. At each primary output, add any activated output-port branch fault to a copy
   of its stem list. Never propagate an output-port branch back into the circuit.
6. Return the union of all observed output lists. `deductive_output_faults`
   exposes the complete per-output sets for inspection and independent checking.

| Gate family | Deductive propagation before adding the local output-stem fault |
| --- | --- |
| BUF / NOT | Copy the input list. Inversion preserves which faults change a signal. |
| AND / NAND, all healthy inputs 1 | Union of all input lists. |
| AND / NAND, at least one healthy input 0 | Intersection of the 0-valued input lists, minus the union of the 1-valued input lists. |
| OR / NOR, all healthy inputs 0 | Union of all input lists. |
| OR / NOR, at least one healthy input 1 | Intersection of the 1-valued input lists, minus the union of the 0-valued input lists. |
| XOR / XNOR | Symmetric difference of all input lists: retain faults appearing an odd number of times. |

These operations preserve fault identity across reconvergent paths. For example,
an ancestor fault can flip two controlling inputs together; intersection retains
it. If it also flips a noncontrolling input, that input blocks the change and set
subtraction removes it. At XOR, the same fault flipping two inputs cancels.
Ordinary union alone would incorrectly label these cases.

The implementation stores explicit Python sets and performs one gate-ordered
propagation pass after healthy simulation. It does not resimulate the circuit for
each fault. Runtime and memory still depend on propagated set sizes, so gains
over serial simulation are workload-dependent.

## Validation and label contract

- Preserve the original benchmark files and verify their recorded SHA-256 hashes.
- Check c17 on all 32 input patterns against an independent Verilog implementation.
- Check c432 on a separate seeded reference sample against the same Verilog tool.
  This checks the sampled patterns, not all 2^36 input combinations.
- Generate Verilog directly from the raw BENCH text using a separate parser and
  native Verilog gate operators. Do not use Python simulation results as expected
  outputs. Compare fault-free and every single-fault output, not only counts.
  Independently compare both serial and deductive outputs; reconstruct deductive
  faulty bits by inverting healthy outputs whose lists contain the selected fault.
- Test reconvergent controlling inputs, parity cancellation, branch isolation,
  and seeded acyclic mixed-gate circuits against the serial reference. Check the
  pilot's complete input/label fingerprint, excluding timing, against its serial run.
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
