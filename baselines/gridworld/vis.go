package main

import (
	"bitbucket.org/dtolpin/gocai/domain/gridworld"
	"bitbucket.org/dtolpin/gocai/domain/gridworld/render"
	"encoding/json"
	"flag"
	"image/png"
	"log"
	"os"
	"path/filepath"
	"strings"
)

func init() {
	flag.Parse()
}

type results struct {
	Returns []float64     `json:"returns"`
	Visits  [][]int       `json:"visits"`
	Actions [][][]float64 `json:"actions"`
}

func main() {
	var (
		name string
		r    results
		gw   gridworld.T
	)
	switch flag.NArg() {
	case 2:
		fname := flag.Arg(0)
		file, err := os.Open(fname)
		if err != nil {
			log.Fatalf("failed to open '%s': %v", fname, err)
		}
		decoder := json.NewDecoder(file)
		if err := decoder.Decode(&gw); err != nil {
			log.Fatalf("failed to decode JSON: %v", err)
		}
		file.Close()

		fname = flag.Arg(1)
		name = strings.TrimSuffix(fname, filepath.Ext(fname))
		file, err = os.Open(fname)
		if err != nil {
			log.Fatalf("failed to open '%s': %v", fname, err)
		}
		decoder = json.NewDecoder(file)
		if err = decoder.Decode(&r); err != nil {
			log.Fatalf("failed to decode JSON: %v", err)
		}
		file.Close()
	default:
		log.Fatalf("Two arguments expected, %d supplied", flag.NArg())
	}
	name = name

	img := render.Grid(gw.Grid)
	img = render.Visits(img, r.Visits, 0, 0)
	img = render.Guide(img, r.Actions)

	imgFile, err := os.Create(name + "-visits.png")
	if err != nil {
		log.Fatal(err)
	}
	if err := png.Encode(imgFile, img); err != nil {
		log.Fatal(err)
	}
	imgFile.Close()
}
