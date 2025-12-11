package model

import (
	"bitbucket.org/dtolpin/gocai/sto/vsmc/trace"
	"bitbucket.org/dtolpin/infergo/ad"
	. "bitbucket.org/dtolpin/infergo/dist/ad"
	"math"
)

type LtE trace.T

func (m *LtE) Observe(allogits []float64) float64 {
	if ad.Called() {
		ad.Enter()
	} else {
		ad.Setup(allogits)
	}
	var nSteps int

	nSteps = len(m.AProbs)
	var nParticles int

	nParticles = len(m.AProbs[0])
	var nActions int

	nActions = len(allogits) / (nSteps * nParticles)
	var uAlpha []float64

	uAlpha = make([]float64, nActions)
	for i := range uAlpha {
		ad.Assignment(&uAlpha[i], ad.Value(1.0))
	}

	var logits []float64
	var alpha []float64

	alpha = make([]float64, nActions)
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

				for ia := range logits {
					ad.Assignment(&alpha[ia], ad.Elemental(math.Exp, &logits[ia]))
				}
				var priorLogprob float64
				ad.Assignment(&priorLogprob, ad.Call(func(_ []float64) {
					Dir.Logp(uAlpha, m.AProbs[is][ip])
				}, 0))
				var logprob float64
				ad.Assignment(&logprob, ad.Call(func(_ []float64) {
					Dir.Logp(alpha, m.AProbs[is][ip])
				}, 0))
				ad.Assignment(&logqs[is], ad.Arithmetic(ad.OpAdd, &logqs[is], &logprob))
				ad.Assignment(&logweights[ip], ad.Arithmetic(ad.OpAdd, &logweights[ip], ad.Arithmetic(ad.OpMul, &m.Temp, (ad.Arithmetic(ad.OpSub, &priorLogprob, &logprob)))))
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
