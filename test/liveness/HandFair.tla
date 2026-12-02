---- MODULE HandFair ----
EXTENDS Naturals
CONSTANT K
VARIABLES x, y
vars == <<x, y>>
Init == x = 0 /\ y = 0
Step(i) == x < K /\ x' = x + 1 /\ y' = i
Idle == x' = x /\ y' = (y + 1) % 2
Next == (\E i \in 0..1 : Step(i)) \/ Idle
Spec == Init /\ [][Next]_vars
\* weak fairness on each Step(i), by hand
FairAll == \A i \in 0..1 : ([]<>~(x < K) \/ []<><<Step(i)>>_vars)
\* only on Step(0)
FairOne == []<>~(x < K) \/ []<><<Step(0)>>_vars
\* a disjunction of three, state and action level mixed
FairMixed == []<>(y = 1) \/ []<><<Step(0)>>_vars \/ []<>(x = K)
Reach == <>(x = K)
P1 == FairAll => Reach
P2 == FairOne => Reach
P3 == FairMixed => Reach
P4 == (<>[](y = 0) /\ <>[](x < K)) => Reach
P5 == (<>[](x > 0) /\ <>[](y = 1) /\ FairAll) => <>[](x = K /\ y = 1)
P6 == FairAll => []<>(y = 0)
P7 == (FairOne /\ FairMixed) => (<>[](x = K) /\ <>[](y \in {0, 1}))
\* P3 as a conjunction of named parts, and split by a quantifier
P8 == P1 /\ P3
P9 == \A i \in 0..1 : (FairMixed => <>(x = K /\ i \in 0..1))
====
