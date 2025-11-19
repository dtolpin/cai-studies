package render

import (
	"bitbucket.org/dtolpin/gocai/domain/gridworld"
	"image"
	"image/color"
	"image/draw"
)

const (
	cellSize   = 36
	cellMargin = cellSize / 6
)

var (
	cellColor = map[int]color.Color{
		gridworld.Pavement: color.RGBA{128, 126, 120, 255},
		gridworld.Meadow:   color.RGBA{52, 124, 56, 255},
		gridworld.Dirt:     color.RGBA{114, 93, 76, 255},
		gridworld.Wall:     color.RGBA{196, 88, 36, 255},
		gridworld.Swamp:    color.RGBA{54, 84, 68, 255},
		gridworld.Goal:     color.RGBA{255, 215, 0, 255},
	}
)

// Grid renders the grid
func Grid(grid [][]int) image.Image {
	x0, y0, x1, y1 :=
		0, 0, len(grid)*cellSize, len(grid[0])*cellSize
	img := image.NewRGBA(image.Rect(x0, y0, x1, y1))
	x := x0
	for i := range grid {
		y := y1 - cellSize
		for j := range grid[i] {
			r := image.Rect(x, y, x+cellSize, y+cellSize)
			draw.Draw(img, r,
				&image.Uniform{cellColor[grid[i][j]]},
				image.ZP,
				draw.Src)
			y -= cellSize
		}
		x += cellSize
	}

	for y := y1 - cellSize; y != y1; y++ {
		img.Set(x0, y, color.RGBA{0, 0, 0, 255})
		img.Set(x0+cellSize-1, y, color.RGBA{0, 0, 0, 255})
	}
	for x := x0; x != x0+cellSize; x++ {
		img.Set(x, y1-cellSize, color.RGBA{0, 0, 0, 255})
		img.Set(x, y1-1, color.RGBA{0, 0, 0, 255})
	}

	return img
}

// Visits renders visit distribution on top of the grid
func Visits(grid [][]int, visits [][]int) image.Image {
	// scale visits within alpha range
	maxVisits := 0
	for _, r := range visits {
		for _, v := range r {
			if v > maxVisits {
				maxVisits = v
			}
		}
	}
	for i := range visits {
		for j := range visits[i] {
			visits[i][j] = (visits[i][j] * 255) / maxVisits
		}
	}

	img := Grid(grid).(draw.Image)
	x := 0
	for i := range visits {
		y := (len(grid[0]) - 1) * cellSize
		for j := range visits[i] {
			r := image.Rect(
				x+cellMargin, y+cellMargin,
				x+cellSize-cellMargin, y+cellSize-cellMargin)
			draw.Draw(img, r,
				&image.Uniform{
					color.RGBA{0, 0, 0, uint8(visits[i][j] % 255)}},
				image.ZP,
				draw.Over)
			y -= cellSize
		}
		x += cellSize
	}

	return img
}
