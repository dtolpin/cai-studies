package gridworld

import (
	"bitbucket.org/dtolpin/gocai/simu"
	"math"
	"math/rand"
)

const (
	StateSize = 2
)

// Cell kinds
const (
	Pavement = iota
	Meadow
	Dirt
	Wall
	Swamp
	Goal
)

// Actions
const (
	Stay = iota
	Right
	Up
	Left
	Down
	NActions
)

// Rewards
var (
	rCell = map[int]float64{
		Pavement: +0.0,
		Meadow:   -0.1,
		Dirt:     -0.5,
		Wall:     -5.0,
		Swamp:    -1.0,
		Goal:     +10.0,
	}

	rAction = map[int]float64{
		Stay:  -0.0,
		Right: -0.05,
		Up:    -0.05,
		Left:  -0.1,
		Down:  -0.1,
	}
)

func init() {
	scale := 1.0
	for i := range rCell {
		rCell[i] *= scale
	}
	for i := range rAction {
		rAction[i] *= scale
	}
}

type T struct {
	Grid  [][]int
	PSucc float64
	S0 []float64
	Xmin, Xmax, Dx,
	Ymin, Ymax, Dy float64
}

type Landscape map[int][][2]int // less obscure typing

func New(width, height int, landscape Landscape, PSucc float64) *T {
	Grid := make([][]int, width)

	for x := range width {
		Grid[x] = make([]int, height)
	}

	for kind, locs := range landscape {
		for _, loc := range locs {
			Grid[loc[0]][loc[1]] = kind
		}
	}

	Dx := 2.0 / float64(width)
	Dy := 2.0 / float64(height)
	Xmin := -1.0 + Dx / 2.0
	Ymin := -1.0 + Dy / 2.0
	Xmax := Xmin + float64(width - 1) * Dx
	Ymax := Ymin + float64(height - 1) * Dy

	S0 := []float64{Xmin, Ymin}

	return &T{
		Grid,
		PSucc,
		S0,
		Xmin, Xmax, Dx,
		Ymin, Ymax, Dy}
}

func (gw *T) StateToLoc(state []float64) (i, j int) {
	i = int(math.Round((state[0] - gw.Xmin) / gw.Dx))
	j = int(math.Round((state[1] - gw.Ymin) / gw.Dy))
	return i, j
}

func (gw *T) LocToState(i, j int) []float64 {
	x := gw.Xmin + float64(i) * gw.Dx
	y := gw.Ymin + float64(j) * gw.Dy
	return []float64{x, y}
}

func (gw *T) Reward(state []float64, action int) float64 {
	i, j := gw.StateToLoc(state)
	r := rCell[gw.Grid[i][j]] + rAction[action]
	return r
}

func (gw *T) Step(state []float64, action int) []float64 {
	return gw.stepU(state, action, rand.Float64(), rand.Float64())
}

// Unit-testable
func (gw *T) stepU(state []float64, action int, u, v float64) []float64 {
	x, y := state[0], state[1]
	if gw.PSucc < u {
		if 0.5 < v {
			switch action {
			case Stay:
				if 0.75 < v {
					action = Right
				} else {
					action = Up
				}
			case Right:
				action = Up
			case Up:
				action = Left
			case Left:
				action = Down
			case Down:
				action = Right
			}
		} else {
			switch action {
			case Stay:
				if 0.25 < v {
					action = Left
				} else {
					action = Down
				}
			case Right:
				action = Down
			case Up:
				action = Right
			case Left:
				action = Up
			case Down:
				action = Left
			}
		}
	}
	switch action {
	case Stay:
	case Right:
		x += gw.Dx
	case Up:
		y += gw.Dy
	case Left:
		x -= gw.Dx
	case Down:
		y -= gw.Dy
	default:
		panic("cannot happen")
	}
	x = min(max(x, gw.Xmin), gw.Xmax)
	y = min(max(y, gw.Ymin), gw.Ymax)
	return []float64{x, y}
}

func (gw *T) SKey(state []float64) int {
	i, j := gw.StateToLoc(state)
	k := i*len(gw.Grid[0]) + j
	return k
}

// Ensure that T implements simu.MDP
var (
	gw T
	_  simu.MDP[int] = &gw
)
