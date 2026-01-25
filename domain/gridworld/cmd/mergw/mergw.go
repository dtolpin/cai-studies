package main

import (
    "flag"
    "fmt"
    "image"
    "image/png"
    "log"
    "os"
)

var (
    OUTPUT = ""
)
    

func init() {
    flag.Usage = func() {
        fmt.Printf("Merge gridworld occupancy and policy maps:\n\tmergw [OPTIONS] VISITS-1.png VISITS-2.png ...\n")
    }
    flag.StringVar(&OUTPUT, "o", OUTPUT, "output image file")
    flag.Parse()
}


func main() {
    var (
        pix []int
        img *image.RGBA
    )
    for i := range flag.NArg() {
        log.Print(flag.Arg(i))
        imgFile, err := os.Open(flag.Arg(i))
        if err != nil {
            log.Fatal(err)
        }
        
        img_, err := png.Decode(imgFile)
        if err != nil {
            log.Fatal(err)
        }
        img = img_.(*image.RGBA)

        if pix == nil {
            pix = make([]int, len(img.Pix))
        } 
        for j := range pix {
            pix[j] += int(img.Pix[j])
        }
    }
    print("%+v", img)
    for j := range len(img.Pix) {
        img.Pix[j] = uint8(pix[j] / flag.NArg())
    }

    imgFile := os.Stdout
    if OUTPUT != "" {
        var err error
        imgFile, err = os.Create(OUTPUT)
        if err != nil {
            log.Fatal(err)
        }
    }
    if err := png.Encode(imgFile, img); err != nil {
        log.Fatal(err)
    }
}
