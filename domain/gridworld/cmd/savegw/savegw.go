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
	gw = gridworld.New(2, 3,
		gridworld.Landscape{
			gridworld.Swamp: {{0, 2}},
			gridworld.Goal:  {{1, 2}},
		},
		0.67, 1)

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
