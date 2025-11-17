package gridworld

import (
	"bitbucket.org/dtolpin/gocai/simu"
)

const (
	Pavement = iota
	Grass 
	Mud
	Wall
	Pit
	Paradise
)

const (
	Stay = iota
	Right
	Up
	Left
	Down
	NActions
)

var (
	rCell = map[int]float64{
		Pavement: 0.0,
		Grass: -0.1,
		Mud: -0.5,
		Wall: -5.0,
		Pit: -1.0,
		Paradise: +1.0,
	}

	rAction = map[int]float64{
		Stay: 0.0,
		Right: -0.05,
		Up: -0.05,
		Left: -0.1,
		Down: -0.1,
	}
)

type T [][]int 

type Landscape map[int][][2]int // less obscure typing

func New(width, height int, landscape Landscape) T {
	grid := T(make([][]int, width))
	for x := range width {
		grid[x] = make([]int, height)
	}

	for kind, locs := range landscape {
		for _, loc := range locs {
			grid[loc[0]][loc[1]] = kind
		}
	}

	return grid
}

func (grid T) Reward(state []float64, action int) float64 {
	x, y := int(state[0]), int(state[1])
	r := rCell[grid[x][y]] + rAction[action]
	return r
}

func (grid T)  Step(state []float64, action int) []float64 {
	x, y := int(state[0]), int(state[1])
	switch action {
		case Stay:
		case Right: x += 1
		case Up: y += 1
		case Left: x -= 1
		case Down: y -= 1
		default: panic("cannot happen")
	}
	x = min(max(x, 0), len(g))
	y = min(max(y, 0), len(g[0]))
	return []float64{float64(x), float64(y)}
}

func (grid T) SKey(state []float64) int {
	x, y := int(state[0]), int(state[1])
	k := x * len(grid) + y
	return k
}

var (
	g T
	_ simu.MDP[int] = g
)
