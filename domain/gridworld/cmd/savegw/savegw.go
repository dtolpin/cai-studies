package main

import (
	"bitbucket.org/dtolpin/gocai/domain/gridworld"
	"encoding/json"
	"log"
	"os"
)

func main() {
	var (
		fname string
		gw    *gridworld.T
	)
	switch len(os.Args) {
	case 1:
		fname = "instance.json"
	case 2:
		fname = os.Args[1]
	}

	gw = gridworld.New(5, 6,
		gridworld.Landscape{
			gridworld.Goal:   {{4, 5}},
			gridworld.Meadow: {{1, 1}, {2, 2}, {3, 3}},
			gridworld.Swamp:  {{0, 4}},
			gridworld.Dirt:   {{1, 0}, {2, 0}, {2, 1}, {3, 0}, {3, 1}, {3, 2}, {4, 0}, {4, 1}, {4, 2}, {4, 3}, {4, 4}},
			gridworld.Wall:   {{2, 3}, {2, 4}},
		},
		0.7)

	file, err := os.Create(fname)
	if err != nil {
		log.Fatalf("failed to open '%s': %v", fname, err)
	}
	defer file.Close()

	encoder := json.NewEncoder(file)
	if err := encoder.Encode(gw); err != nil {
		log.Fatalf("failed to encode %v as JSON: %v", gw, err)
	}
}
