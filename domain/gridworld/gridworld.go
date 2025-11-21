package gridworld

import (
	"bitbucket.org/dtolpin/gocai/simu"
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
		Pavement: 0.0,
		Meadow:   -0.1,
		Dirt:     -0.5,
		Wall:     -5.0,
		Swamp:    -1.0,
		Goal:     +2.0,
	}

	rAction = map[int]float64{
		Stay:  -0.0,
		Right: -0.05,
		Up:    -0.05,
		Left:  -1,
		Down:  -1,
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
}

type Landscape map[int][][2]int // less obscure typing

func New(width, height int, landscape Landscape, PSucc float64) *T {
	grid := make([][]int, width)

	for x := range width {
		grid[x] = make([]int, height)
	}

	for kind, locs := range landscape {
		for _, loc := range locs {
			grid[loc[0]][loc[1]] = kind
		}
	}

	return &T{grid, PSucc}
}

func (gw *T) Reward(state []float64, action int) float64 {
	x, y := int(state[0]), int(state[1])
	r := rCell[gw.Grid[x][y]] + rAction[action]
	return r
}

func (gw *T) Step(state []float64, action int) []float64 {
	return gw.stepU(state, action, rand.Float64(), rand.Float64())
}

// Unit-testable
func (gw *T) stepU(state []float64, action int, u, v float64) []float64 {
	x, y := int(state[0]), int(state[1])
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
		x += 1
	case Up:
		y += 1
	case Left:
		x -= 1
	case Down:
		y -= 1
	default:
		panic("cannot happen")
	}
	x = min(max(x, 0), len(gw.Grid)-1)
	y = min(max(y, 0), len(gw.Grid[0])-1)
	return []float64{float64(x), float64(y)}
}

func (gw *T) SKey(state []float64) int {
	x, y := int(state[0]), int(state[1])
	k := x*len(gw.Grid[0]) + y
	return k
}

// Ensure that T implements simu.MDP
var (
	gw T
	_  simu.MDP[int] = &gw
)
