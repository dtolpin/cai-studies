package model

import (
	. "bitbucket.org/dtolpin/infergo/dist"
	"math"
	"math/rand"
	"testing"
)

// logpy computes log evidence straightforwardly, as a surrogate
// for the ground truth.
func logpy(
	logits [][][]float64,
	proposed [][]bool,
	actions [][]int,
	priorLogprob [][]float64,
	rewards [][]float64,
	resampled []bool,
) float64 {
	nSteps := len(logits)
	nParticles := len(logits[0])
	nActions := len(logits[0][0])
	pys := make([]float64, nSteps)
	qs := make([]float64, nSteps)
	w := make([]float64, nParticles)
	for is := range nSteps {
		pys[is] = 1.0
		qs[is] = 1.0
	}
	for ip := range nParticles {
		w[ip] = 1.0
	}
	p := make([]float64, nActions)
	for is := range nSteps {
		for ip := range nParticles {
			w[ip] *= math.Exp(rewards[is][ip])
			if proposed[is][ip] {
				D.SoftMax(logits[is][ip], p)
				w[ip] *= math.Exp(priorLogprob[is][ip]) / p[actions[is][ip]]
				qs[is] *= p[actions[is][ip]]
			}
		}
		if resampled[is] {
			W := 0.0
			for _, wp := range w {
				W += wp
			}
			pys[is] = W / float64(nParticles)
			for ip := range nParticles {
				w[ip] = 1.0
			}
		}

	}

	pd := 0.0 // path derivative
	sf := 0.0 // score function
	for is_ := range nSteps {
		is := nSteps - is_ - 1
		pd += math.Log(pys[is])
		sf += math.Log(qs[is]) * pd
	}

	return sf + pd
}

func TestLtE(t *testing.T) {
	log1_3 := -math.Log(3)
	for _, c := range []struct {
		logits       [][][]float64
		proposed     [][]bool
		actions      [][]int
		priorLogprob [][]float64
		rewards      [][]float64
		resampled    []bool
		temp         float64
	}{
		{ // 1x1x3
			logits:       [][][]float64{{{0, 0, 0}}},
			proposed:     [][]bool{{true}},
			actions:      [][]int{{1}},
			priorLogprob: [][]float64{{log1_3}},
			rewards:      [][]float64{{0}},
			resampled:    []bool{true},
			temp:         1.0,
		},
		{ // 3x2x3
			logits: [][][]float64{
				{{0, 0, 0}, {0, 1, 2}},
				{{-2, 0, -3}, {2, 0, 1}},
				{{2, 1, 0}, {-1, -2, -1}},
			},
			proposed:     [][]bool{{true, true}, {true, true}, {true, true}},
			actions:      [][]int{{1, 0}, {2, 0}, {1, 2}},
			priorLogprob: [][]float64{{log1_3, log1_3}, {log1_3, log1_3}, {log1_3, log1_3}},
			rewards:      [][]float64{{0, -1}, {-2, -2}, {2, 3}},
			resampled:    []bool{true, true, true},
			temp:         1.0,
		},
	} {
		nSteps := len(c.logits)
		nParticles := len(c.logits[0])
		nActions := len(c.logits[0][0])

		t.Logf("%d×%d×%d", nSteps, nParticles, nActions)
		for _, random := range []bool{false, true} {
			if random {
				t.Log("random")
				for is := range nSteps {
					for ip := range nParticles {
						for ia := range nActions {
							c.logits[is][ip][ia] = rand.NormFloat64()
						}
						c.actions[is][ip] = rand.Intn(nActions)
						c.rewards[is][ip] = rand.NormFloat64()
					}
				}
			} else {
				t.Log("given")
			}

			x := make([]float64, nSteps*nParticles*nActions)
			i := 0
			for is := range nSteps {
				for ip := range nParticles {
					for ia := range nActions {
						x[i] = c.logits[is][ip][ia]
						i++
					}
				}
			}
			logpyExp := logpy(
				c.logits, c.proposed, c.actions,
				c.priorLogprob, c.rewards, c.resampled)
			logpyGot := (&LtE{
				nil,
				c.proposed,
				c.actions,
				c.priorLogprob,
				c.rewards,
				c.resampled,
				c.temp,
			}).Observe(x)
			if math.Abs(logpyGot-logpyExp) > 1e-6 {
				t.Errorf("expected %f, got %f", logpyExp, logpyGot)
			}
		}
	}
}
