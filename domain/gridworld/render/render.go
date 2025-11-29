package render

import (
	"bitbucket.org/dtolpin/gocai/domain/gridworld"
	"image"
	"image/color"
	"image/draw"
)

const (
	cellSize   = 72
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

	gridColor = color.RGBA{0, 0, 0, 255}
	probColor = color.RGBA{223, 191, 223, 255}
)

// Grid renders the grid
func Grid(grid [][]int) draw.Image {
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

	return img
}

// Visits renders visit distribution on top of the grid
func Visits(img draw.Image, visits [][]int, iStart, jStart int) draw.Image {
	xStart := iStart * cellSize
	yStart := (len(visits[0]) - jStart) * cellSize
	for y := yStart - cellSize; y != yStart; y++ {
		img.Set(xStart, y, gridColor)
		img.Set(xStart+cellSize-1, y, gridColor)
	}
	for x := xStart; x != xStart+cellSize; x++ {
		img.Set(x, yStart-cellSize, gridColor)
		img.Set(x, yStart-1, gridColor)
	}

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
			visits[i][j] = visits[i][j] * 255 / maxVisits
		}
	}

	x := 0
	for i := range visits {
		y := (len(visits[0]) - 1) * cellSize
		for j := range visits[i] {
			r := image.Rect(
				x+cellMargin, y+cellMargin,
				x+cellSize-cellMargin, y+cellSize-cellMargin)
			draw.Draw(img, r,
				&image.Uniform{
					color.RGBA{0, 0, 0, uint8(visits[i][j])}},
				image.ZP,
				draw.Over)
			y -= cellSize
		}
		x += cellSize
	}

	return img
}

func Guide(img draw.Image, probs [][][]float64) draw.Image {
	one := float64(cellSize / 2)
	x := 0
	for i := range probs {
		y := (len(probs[0]) - 1) * cellSize
		for j := range probs[i] {

			xp0 := x + cellSize/2
			xp1 := xp0 + int(one*probs[i][j][gridworld.Right])
			for xp := xp0; xp != xp1; xp++ {
				img.Set(xp, y+cellSize/2, probColor)
			}

			yp0 := y + cellSize/2
			yp1 := yp0 - int(one*probs[i][j][gridworld.Up])
			for yp := yp0; yp != yp1; yp-- {
				img.Set(x+cellSize/2, yp, probColor)
			}

			xp0 = x + cellSize/2
			xp1 = xp0 - int(one*probs[i][j][gridworld.Left])
			for xp := xp0; xp != xp1; xp-- {
				img.Set(xp, y+cellSize/2, probColor)
			}

			yp0 = y + cellSize/2
			yp1 = yp0 + int(one*probs[i][j][gridworld.Down])
			for yp := yp0; yp != yp1; yp++ {
				img.Set(x+cellSize/2, yp, probColor)
			}

			y -= cellSize
		}
		x += cellSize
	}

	return img
}
