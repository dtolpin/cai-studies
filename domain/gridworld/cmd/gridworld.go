package main

import (
	"bitbucket.org/dtolpin/gocai/domain/gridworld"
	"bitbucket.org/dtolpin/gocai/domain/gridworld/render"
	"bitbucket.org/dtolpin/gocai/simu"
	_ "bitbucket.org/dtolpin/gocai/vsmc"
	"bitbucket.org/dtolpin/gomlp/mlp"
	"encoding/json"
	"flag"
	"fmt"
	"image/png"
	"log"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
	"time"
)

var (
	NEPOCHS = 100
	RATE    = 1e-4

	NPARTICLES = 100
	NSTEPS     = 20
	MPARTICLES = 0

	NLAYERS = 1
	LRWIDTH = 16

	IMGPATH = "."
)

func init() {
	rand.Seed(time.Now().UnixNano())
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
		"number of evaluation particles (default nparticles)")
	flag.IntVar(&NSTEPS, "nsteps", NSTEPS,
		"number of MDP steps")
	flag.IntVar(&NLAYERS, "nlayers", NLAYERS,
		"number of hidden layers in policy MLP")
	flag.IntVar(&LRWIDTH, "lrwidth", LRWIDTH,
		"hidden layer width of policy MLP")
	flag.StringVar(&IMGPATH, "imgpath", IMGPATH,
		"path to instance renditions")

	flag.Parse()
	if MPARTICLES == 0 {
		MPARTICLES = NPARTICLES
	}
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

	var wids []int
	wids = append(wids, gridworld.StateSize)
	for range NLAYERS {
		wids = append(wids, LRWIDTH)
	}
	wids = append(wids, gridworld.NActions)
	model := mlp.New(wids)
	guide := simu.MLPGuide{model}

	// TODO: inference

	// Evaluate the inferred guide
	// Collect visits along the way
	visits := make([][]int, len(gw.Grid))
	for i := range visits {
		visits[i] = make([]int, len(gw.Grid[i]))
	}
	er := 0.0
	for range MPARTICLES {
		state := []float64{0, 0}
		for range NSTEPS {
			x, y := int(state[0]), int(state[1])
			visits[x][y] += 1
			action := simu.Sample(guide.Probs(state))
			er += gw.Reward(state, action)
			state = gw.Step(state, action)
		}
	}
	er /= float64(MPARTICLES)
	log.Printf("visits: %v", visits)
	log.Printf("expected reward: %.3f", er)

	// Render visit distribution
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
