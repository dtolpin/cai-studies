Sat 22 Nov 2025 19:12:21 IST

Todo:
* Compare the posterior learned by VSMC to the posterior
  inferred in another way.
* Implement table-based guide --- each state has its own
  multinomial distribution represented by a vector of 
  logits to propose from. This does not generalize but
  easy to check.
* Understand what happens when we optimize logpy past
  convergence. Why does the evidence decrease but the
  expected reward goes up?
