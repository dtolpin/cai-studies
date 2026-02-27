package mlp

import (
	"math"
	"math/rand"
)

// Layer is a network layer.
type Layer interface {
	// Forward passes x through the layer and stores the rezult
	// in tz.  without facilitating gradient computation.
	Forward(θ, x, tz []float64)
	// Backward backpropagates δz through the layer, computing
	// parameter and data gradients.
	Backward(θ, xt, δz, δxt, δθ []float64)
	// Nθ returns the number of parameters.
	Nθ() int
	// Nx returns the input size.
	Nx() int
	// Nt returns the total output size of all intermediate
	// layers. 't' is for 'tape', the intermediate outputs are
	// for backpropagation.
	Nt() int
	// Nz returns the output size.
	Nz() int
	// Init initializes the layer's parameters.
	Init(θ []float64)
}

type linear struct {
	wid_in, wid_out int
}

func newLinear(wid_in, wid_out int) *linear {
	return &linear{wid_in, wid_out}
}

func (m *linear) decode(θ []float64) (
	w [][]float64, b []float64,
) {
	w = make([][]float64, m.wid_out)
	for i := range m.wid_out {
		w[i], θ = θ[:m.wid_in], θ[m.wid_in:]
	}
	b = θ

	return w, b
}

func (m *linear) Forward(θ, x, tz []float64) {
	w, b := m.decode(θ)
	for i := range w {
		tz[i] = b[i]
		for j := range w[0] {
			tz[i] += w[i][j] * x[j]
		}
	}
}

func (m *linear) Backward(θ, xt, δz, δxt, δθ []float64) {
	// Backpropagate to input with old w and b
	w, b := m.decode(θ)
	for j := range w[0] {
		δxt[j] = 0
		for i := range w {
			δxt[j] += w[i][j] * δz[i]
		}
	}

	// Compute the gradients of w and b
	iθ := 0
	for i := range w {
		for j := range w[i] {
			δθ[iθ] += δz[i] * xt[j]
			iθ++
		}
	}
	for i := range b {
		δθ[iθ] += δz[i]
		iθ++
	}
}

func (m *linear) Nθ() int { return m.wid_out * (m.wid_in + 1) }
func (m *linear) Nx() int { return m.wid_in }
func (m *linear) Nt() int { return 0 }
func (m *linear) Nz() int { return m.wid_out }

func (m *linear) Init(θ []float64) {
	// Kaming He initialization
	// weights are inialized from N(0, √2/wid_in)
	σ := math.Sqrt(2.0 / float64(m.wid_in))
	for i := range m.wid_out * m.wid_in {
		θ[i] = σ * rand.NormFloat64()
	}
	// biases are zero
}

// Rectified linear unit
type relu struct {
	wid int
}

func newRelu(wid int) *relu {
	return &relu{wid}
}

func (m *relu) Forward(θ, x, tz []float64) {
	for i := range m.wid {
		if x[i] >= 0 {
			tz[i] = x[i]
		} else {
			tz[i] = 0
		}
	}
}

func (m *relu) Backward(θ, xt, δz, δxt, δθ []float64) {
	for i := range m.wid {
		if xt[i] >= 0 {
			δxt[i] = δz[i]
		} else {
			δxt[i] = 0
		}
	}
}

func (m *relu) Nθ() int { return 0 }
func (m *relu) Nx() int { return m.wid }
func (m *relu) Nt() int { return 0 }
func (m *relu) Nz() int { return m.wid }

func (*relu) Init([]float64) {}

// MLP is a multilayer perceptron with ReLU activations.
// An MLP instance contains a tape. Forward() writes to the
// tape and Backward() reads from it.
type MLP struct {
	layers []Layer
}

// New creates an instance of MLP and returns a pointer to
// the instance.
func New(wids []int) *MLP {
	var layers []Layer
	wid_in, wid_out, wids := wids[0], wids[1], wids[2:]
	for len(wids) > 0 {
		layers = append(layers, newLinear(wid_in, wid_out),
			newRelu(wid_out))
		wid_in, wid_out, wids = wid_out, wids[0], wids[1:]
	}
	layers = append(layers, newLinear(wid_in, wid_out))

	return &MLP{layers}
}

// Forward passes input x through the layers and accumulates in
// tz the outputs of all layers, concatenated.
func (m *MLP) Forward(θ, x, tz []float64) {
	// Pass forward through layers
	for _, l := range m.layers {
		nθ, nt, nz := l.Nθ(), l.Nt(), l.Nz()
		l.Forward(θ, x, tz)
		θ, x, tz = θ[nθ:], tz, tz[nt+nz:]
	}
}

func (m *MLP) Backward(θ, xt, δz, δxt, δθ []float64) {
	for i := range m.layers {
		l := m.layers[len(m.layers)-i-1]
		nθ, nx := l.Nθ(), l.Nx()

		l.Backward(θ[len(θ)-nθ:], xt[len(xt)-nx:], δz,
			δxt[len(δxt)-nx:], δθ[len(δθ)-nθ:])
		θ, xt, δz, δxt, δθ =
			θ[:len(θ)-nθ], xt[:len(xt)-nx], δxt[len(δxt)-nx:],
			δxt[:len(δxt)-nx], δθ[:len(δθ)-nθ]
	}
}

func (m *MLP) Nθ() int {
	nθ := 0
	for _, l := range m.layers {
		nθ += l.Nθ()
	}
	return nθ
}

func (m *MLP) Nx() int {
	return m.layers[0].Nx()
}

func (m *MLP) Nt() int {
	nt := 0
	for _, l := range m.layers {
		nt += l.Nt() + l.Nz()
	}
	nt -= m.Nz()
	return nt
}

func (m *MLP) Nz() int {
	return m.layers[len(m.layers)-1].Nz()

}

func (m *MLP) Init(θ []float64) {
	for _, l := range m.layers {
		l.Init(θ)
		θ = θ[l.Nθ():]
	}
}
