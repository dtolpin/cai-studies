Sun Feb 15 11:58:15 AM IST 2026
DONE:
    Everything seems to work

Wed Feb 11 07:01:27 PM IST 2026
TODO:
    dot graph for tireworld instances

DONE:
    Tireworld is breathing

Tue 20 Jan 2026 23:22:09 IST
TODO:
	* In the paper: two figures and table (swamp, stuck, goal) for 5.json

Sun 21 Dec 2025 01:47:31 IST
TODO:
	* Partial mixture

Sat  6 Dec 2025 20:31:00 IST
DONE
	* unist test for stochastic VSMC

TODO:
	* Handcoded RDDL domain - academic advising?

Thu  4 Dec 2025 13:33:30 IST
DONE:
	* stochastic VSMC appears to work well enough for publication.

TODO:
    * unit test for stochastic VSMC

Wed  3 Dec 2025 10:59:13 IST
TODO:
	* What is the proposal and what is the randomness in sto/vsmc????

Tue  2 Dec 2025 23:10:37 IST
DONE:
* Annealing by scaling down the difference between logprior and logproposal
* vsmc moved to det/vsmc

TODO:
* sto/vsmc

Sun 30 Nov 2025 12:25:41 IST
DONE:
* Fixed the SMC sweep (the action->state cache had a bug), gradients are right

TODO:
* Breathe deeply
* Reconsider learning the prior and proposal together by
  stopping the gradient through the prior in the model

Sun 30 Nov 2025 00:28:12 IST
DONE:
* Right surrogate objective

TODO:
* THE GRADIENTS DO NOT BACKPROPAGATE PROPERLY, probably in mlpevd or in gomlp.
* Policy learning
* Rewards depend on next state

Fri 28 Nov 2025 10:08:40 IST
My gradient is wrong because categorical distribution
is not reparametrizable. Figure out how to do this
right. Read pyro tutorial and experiment with pyro 
first.

Thu 27 Nov 2025 16:34:48 IST
Done:
 * Adaptive resampling, should be simple
 * Option for minimum ESS
 * Option for stochastic policies (works worse as expected)
Todo:
* Stopping --- review what ChatGPT hallucinated about it.
* Compare the posterior learned by VSMC to the posterior
  inferred in another way.
* Implement table-based guide --- each state has its own
  multinomial distribution represented by a vector of 
  logits to propose from. This does not generalize but
  easy to check.
* MAP policy learning.

Sat 22 Nov 2025 19:12:21 IST
To do:
 * Adaptive resampling, should be simple

Sun 23 Nov 2025 11:30:20 IST

To do:
* Compare the posterior learned by VSMC to the posterior
  inferred in another way.
* Implement table-based guide --- each state has its own
  multinomial distribution represented by a vector of 
  logits to propose from. This does not generalize but
  easy to check.
* Understand what happens when we optimize logpy past
  convergence. Why does the evidence decrease but the
  expected reward goes up?
