package model

import (
	"bitbucket.org/dtolpin/infergo/ad"
	. "bitbucket.org/dtolpin/infergo/dist/ad"
	"math"
)

type LTE struct {
	Proposed  [][]bool
	Actions   [][]int
	Rewards   [][]float64
	Resampled []bool
	MAP       bool
}

func (m *LTE) Observe(allogits []float64) float64 {
	if ad.Called() {
		ad.Enter()
	} else {
		ad.Setup(allogits)
	}
	var nSteps int

	nSteps = len(m.Actions)
	var nParticles int

	nParticles = len(m.Actions[0])
	var nActions int

	nActions = len(allogits) / (nSteps * nParticles)

	var logits []float64
	var logpys []float64

	logpys = make([]float64, nSteps)
	var logqs []float64

	logqs = make([]float64, nSteps)
	var logweights []float64

	logweights = make([]float64, nParticles)
	for is := range nSteps {
		for ip := range nParticles {
			ad.Assignment(&logweights[ip], ad.Arithmetic(ad.OpAdd, &logweights[ip], &m.Rewards[is][ip]))
			logits, allogits = allogits[:nActions], allogits[nActions:]
			if m.Proposed[is][ip] {
				var logZ float64
				ad.Assignment(&logZ, ad.Call(func(_ []float64) {
					D.LogSumExp(logits)
				}, 0))
				var logprob float64
				ad.Assignment(&logprob, ad.Arithmetic(ad.OpSub, &logits[m.Actions[is][ip]], &logZ))
				var priorLogprob float64
				if m.MAP {
					ad.Assignment(&priorLogprob, ad.Value(float64(logprob)))
				} else {
					ad.Assignment(&priorLogprob, ad.Arithmetic(ad.OpNeg, ad.Elemental(math.Log, ad.Value(float64(len(logits))))))
				}
				ad.Assignment(&logweights[ip], ad.Arithmetic(ad.OpAdd, &logweights[ip], ad.Arithmetic(ad.OpSub, &priorLogprob, &logprob)))
				ad.Assignment(&logqs[is], ad.Arithmetic(ad.OpAdd, &logqs[is], &logprob))
			}
		}
		if m.Resampled[is] {
			ad.Assignment(&logpys[is], ad.Arithmetic(ad.OpSub, ad.Call(func(_ []float64) {
				D.LogSumExp(logweights)
			}, 0), ad.Elemental(math.Log, ad.Value(float64(nParticles)))))
			for ip := range nParticles {
				ad.Assignment(&logweights[ip], ad.Value(0.0))
			}
		}
	}
	var pd float64
	ad.Assignment(&pd, ad.Value(0.0))
	var sf float64
	ad.Assignment(&sf, ad.Value(0.0))
	for is_ := range nSteps {
		var is int

		is = nSteps - is_ - 1
		ad.Assignment(&pd, ad.Arithmetic(ad.OpAdd, &pd, &logpys[is]))
		ad.Assignment(&sf, ad.Arithmetic(ad.OpAdd, &sf, ad.Arithmetic(ad.OpMul, &logqs[is], ad.Value(float64(pd)))))
	}

	return ad.Return(ad.Arithmetic(ad.OpAdd, &sf, &pd))
}
