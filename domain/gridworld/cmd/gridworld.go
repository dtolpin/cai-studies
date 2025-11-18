package main

import (
	"bitbucket.org/dtolpin/gocai/domain/gridworld"
	"bitbucket.org/dtolpin/gocai/domain/gridworld/render"
	"encoding/json"
	"flag"
	"fmt"
	"image/png"
	"log"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
)

var (
	NPARTICLES = 10
	NSTEPS     = 10
	IMGPATH    = "."
)

func init() {
	flag.Usage = func() {
		fmt.Printf("gridworld [OPTIONS] [INSTANCE.json]\n")
		flag.PrintDefaults()
	}

	flag.IntVar(&NPARTICLES, "n", NPARTICLES, "number of SMC particles")
	flag.IntVar(&NSTEPS, "s", NSTEPS, "number of MDP steps")
	flag.StringVar(&IMGPATH, "imgpath", IMGPATH, "path to instance renditions")
}

func main() {
	flag.Parse()

	var (
		name string
		gw   *gridworld.T
	)
	if flag.NArg() == 0 {
		name = "builtin"
		gw = gridworld.New(3, 6,
			gridworld.Landscape{
				gridworld.Meadow: {{1, 1}, {2, 3}, {2, 4}},
				gridworld.Goal:   {{2, 5}},
				gridworld.Wall:   {{0, 4}, {1, 4}},
			},
			0.8)
		// Run on built-in gridworld instance.
	} else {
		fname := flag.Arg(0)
		name = strings.TrimSuffix(filepath.Base(fname), filepath.Ext(fname))
		gw = &gridworld.T{}
		file, err := os.Open(fname)
		if err != nil {
			log.Fatalf("failed to open '%s': %v", fname, err)
		}
		defer file.Close()

		decoder := json.NewDecoder(file)
		if err := decoder.Decode(gw); err != nil {
			log.Fatalf("failed to decode JSON: %v", err)
		}
	}

	log.Printf("instance %s: %+v", name, *gw)
	for i := range gw.Grid {
		var row strings.Builder
		row.WriteString("grid: ")
		for j := range gw.Grid[i] {
			row.WriteRune(
				rune("=^-|~*"[gw.Grid[len(gw.Grid)-i-1][j]]))
			row.WriteRune(' ')
		}
		log.Println(row.String())
	}

	// Render domain grid
	gridImg := render.Grid(gw.Grid)

	gridImgFile, err := os.Create(
		filepath.Join(IMGPATH, name+"-grid.png"))
	if err != nil {
		log.Fatal(err)
	}
	defer gridImgFile.Close()

	if err := png.Encode(gridImgFile, gridImg); err != nil {
		log.Fatal(err)
	}

	// TODO: inference

	// Render visit distribution
	visits := make([][]int, len(gw.Grid))
	for i := range visits {
		visits[i] = make([]int, len(gw.Grid[i]))
	}
	// TODO: fill in visits after inference
	for i := range visits {
		for j := range visits[i] {
			visits[i][j] = rand.Intn(128)
		}
	}
	visitsImg := render.Visits(gw.Grid, visits)

	visitsImgFile, err := os.Create(
		filepath.Join(IMGPATH, name+"-visits.png"))
	if err != nil {
		log.Fatal(err)
	}
	defer visitsImgFile.Close()

	if err := png.Encode(visitsImgFile, visitsImg); err != nil {
		log.Fatal(err)
	}
}
