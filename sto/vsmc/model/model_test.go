package model

import (
	"gonum.org/v1/gonum/stat/distmv"
	"math"
	"math/rand"
	"testing"
)

// logpy computes log evidence straightforwardly, as a surrogate
// for the ground truth.
func logpy(
	logits [][][]float64,
	proposed [][]bool,
	aprobs [][][]float64,
	rewards [][]float64,
	resampled []bool,
	temp float64,
	ualpha float64,
) float64 {
	nSteps := len(logits)
	nParticles := len(logits[0])
	nActions := len(logits[0][0])

	uAlpha := make([]float64, nActions)
	for i := range uAlpha {
		uAlpha[i] = ualpha
	}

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
	alpha := make([]float64, nActions)
	for is := range nSteps {
		for ip := range nParticles {
			w[ip] *= math.Exp(rewards[is][ip])
			if proposed[is][ip] {
				for ia := range logits[is][ip] {
					alpha[ia] = math.Exp(logits[is][ip][ia])
				}
				ud := distmv.NewDirichlet(uAlpha, nil)
				d := distmv.NewDirichlet(alpha, nil)
				w[ip] *= ud.Prob(aprobs[is][ip]) / d.Prob(aprobs[is][ip])
				qs[is] *= d.Prob(aprobs[is][ip])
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
	for _, c := range []struct {
		logits    [][][]float64
		proposed  [][]bool
		aprobs    [][][]float64
		rewards   [][]float64
		resampled []bool
		temp      float64
		ualpha    float64
	}{
		{ // 1x1x3
			logits:    [][][]float64{{{0, 0, 0}}},
			proposed:  [][]bool{{true}},
			aprobs:    [][][]float64{{{0.33, 0.33, 0.34}}},
			rewards:   [][]float64{{0}},
			resampled: []bool{true},
			temp:      1.0,
			ualpha:    0.3,
		},
		{ // 3x2x3
			logits: [][][]float64{
				{{0, 0, 0}, {0, 1, 2}},
				{{-2, 0, -3}, {2, 0, 1}},
				{{2, 1, 0}, {-1, -2, -1}},
			},
			proposed: [][]bool{{true, true}, {true, true}, {true, true}},
			aprobs: [][][]float64{
				{{0.34, 0.33, 0.33}, {0.5, 0.5, 0.25}},
				{{0.25, 0.5, 0.5}, {0.8, 0.1, 0.1}},
				{{0.3, 0.4, 0.3}, {0.1, 0.2, 0.7}},
			},
			rewards:   [][]float64{{0, -1}, {-2, -2}, {2, 3}},
			resampled: []bool{true, false, true},
			temp:      1.0,
			ualpha:    0.1,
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
				c.logits,
				c.proposed,
				c.aprobs,
				c.rewards,
				c.resampled,
				c.temp,
				c.ualpha)
			logpyGot := (&LtE{
				nil,
				c.proposed,
				c.aprobs,
				c.rewards,
				c.resampled,
				c.temp,
				c.ualpha,
			}).Observe(x)
			if math.Abs(logpyGot-logpyExp) > 1e-6 {
				t.Errorf("expected %f, got %f", logpyExp, logpyGot)
			}
		}
	}
}
