---- MODULE SafetyShaped ----
(* A temporal property whose counterexamples are finite behaviours: once x has been 1, it must never
   be 3. TLC reports the violation during the search, when the state x = 3 has been expanded, with
   the exit status of an invariant violation (test/lncheck.test.ts). With a fairness condition in
   the specification the property is checked on the state graph like any liveness property. *)
EXTENDS Naturals
VARIABLE x
Init == x = 0
Step == x < 3 /\ x' = x + 1
Count == x' = x + 1
Spec == Init /\ [][Step]_x
Unbounded == Init /\ [][Count]_x
Fair == Spec /\ WF_x(Step)
NeverThree == [](x = 1 => [](x # 3))
\* holds in every behaviour: a second property beside NeverThree
StartsAtZero == <>(x = 0)
====
