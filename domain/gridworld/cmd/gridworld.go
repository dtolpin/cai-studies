package main

import (
	"bitbucket.org/dtolpin/gocai/domain/gridworld"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"os"
	"strings"
)

var (
	NPARTICLES = 10
	NSTEPS     = 10
)

func init() {
	flag.Usage = func() {
		fmt.Printf("gridworld [OPTIONS] [INSTANCE.json]\n")
		flag.PrintDefaults()
	}

	flag.IntVar(&NPARTICLES, "n", NPARTICLES, "number of SMC particles")
	flag.IntVar(&NSTEPS, "s", NSTEPS, "number of MDP steps")
}

func main() {
	flag.Parse()

	var gw *gridworld.T
	if flag.NArg() == 0 {
		gw = gridworld.New(3, 6,
			gridworld.Landscape{
				gridworld.Meadow:    {{1, 1}, {2, 3}, {2, 4}},
				gridworld.Goal: {{2, 5}},
				gridworld.Wall:     {{0, 4}, {1, 4}},
			},
			0.8)
		// Run on built-in gridworld instance.
	} else {
		gw = &gridworld.T{}
		fname := flag.Arg(0)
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

	log.Printf("instance: %+v", *gw)
	for i := range gw.Grid {
		var row strings.Builder
		row.WriteString("grid: ")
		for j := range gw.Grid[i] {
			row.WriteRune(
				rune("=^~|#*"[gw.Grid[len(gw.Grid) - i - 1][j]]))
			row.WriteRune(' ')
		}
		log.Println(row.String())
	}

}
