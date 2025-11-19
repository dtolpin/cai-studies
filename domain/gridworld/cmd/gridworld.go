package main

import (
	"bitbucket.org/dtolpin/gocai/domain/gridworld"
	"bitbucket.org/dtolpin/gocai/domain/gridworld/render"
	_ "bitbucket.org/dtolpin/gocai/simu"
	_ "bitbucket.org/dtolpin/gocai/vsmc"
	"bitbucket.org/dtolpin/gomlp/mlp"
	"encoding/json"
	"flag"
	"fmt"
	"image/png"
	"log"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"slices"
	"strings"
)

var (
	NEPOCHS = 100
	RATE    = 1e-4

	NPARTICLES = 10
	NSTEPS     = 10
	MPARTICLES = -1

	NLAYERS = 1
	LRWIDTH = 16

	IMGPATH = "."
)

func init() {
	flag.Usage = func() {
		fmt.Printf("gridworld [OPTIONS] [INSTANCE.json]\n")
		flag.PrintDefaults()
	}

	flag.IntVar(&NEPOCHS, "nepochs", NEPOCHS,
		"number of optimization epochs")
	flag.Float64Var(&RATE, "rate", RATE,
		"learning rate")
	flag.IntVar(&NPARTICLES, "nparticles", NPARTICLES,
		"number of SMC particles")
	flag.IntVar(&MPARTICLES, "mparticles", MPARTICLES,
		"number of evaluation particles")
	flag.IntVar(&NSTEPS, "nsteps", NSTEPS,
		"number of MDP steps")
	flag.IntVar(&NLAYERS, "nlayers", NLAYERS,
		"number of hidden layers in policy MLP")
	flag.IntVar(&LRWIDTH, "lrwidth", LRWIDTH,
		"hidden layer width of policy MLP")
	flag.StringVar(&IMGPATH, "imgpath", IMGPATH,
		"path to instance renditions")

	flag.Parse()
	if MPARTICLES == -1 {
		MPARTICLES = NPARTICLES
	}
}

func makeGuide(m *mlp.MLP) func([]float64) []float64 {
	guide := func(state []float64) (probs []float64) {
		θ := make([]float64, m.Nθ())
		xtz := make([]float64, m.Nx()+m.Nt()+m.Nz())
		x, tz, z := xtz[:m.Nx()], xtz[m.Nx():], xtz[m.Nx()+m.Nt():]

		copy(x, state)
		m.Forward(θ, x, tz)

		// logits to probs
		zMax := slices.Max(z)
		probs = make([]float64, len(z))
		Z := 0.0
		for i := range z {
			probs[i] = math.Exp(z[i] - zMax)
			Z += probs[i]
		}
		for i := range probs {
			probs[i] /= Z
		}

		return probs
	}

	return guide

}

func main() {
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
	for j := range gw.Grid[0] {
		var row strings.Builder
		row.WriteString("grid: ")
		for i := range gw.Grid {
			row.WriteRune(
				rune("=^-|~*"[gw.Grid[i][len(gw.Grid[0])-j-1]]))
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

	/*

		var wids []int
		wids = append(wids, gridworld.StateSize)
		for i := range NLAYERS {
			wids = append(wids, LRWIDTH)
		}
		wids  = append(wids, gridworld.NActions)
		gm := mlp.New(wids)  // guide model
		guide = func(state []float64) {
			logits := gm(state)

	*/
	// TODO: inference

	visits := make([][]int, len(gw.Grid))
	for i := range visits {
		visits[i] = make([]int, len(gw.Grid[i]))
	}

	/*
		// TODO: evaluation run of the inferred policy
		for ip := range MPARTICLES {
			state := []float64{0, 0}
			for is := range NSTEPS {
				x, y := int(state[0]), int(state[1])
				visits[y][x] += 1
			}
			action := simu.Sample(guide(state))
			state = gw.Step(state, action)
		}
	*/

	// Render visit distribution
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
