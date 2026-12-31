// bowtie scores bow-tie severity on elongated diamonds from their photos.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"sort"

	"github.com/Calavera-New-York/bowtie-vision/internal/bowtie"
)

func main() {
	if len(os.Args) < 2 {
		usage()
	}
	var err error
	switch os.Args[1] {
	case "score":
		err = cmdScore(os.Args[2:])
	case "run":
		err = cmdRun(os.Args[2:], false)
	case "export":
		err = cmdRun(os.Args[2:], true)
	case "train":
		err = cmdTrain(os.Args[2:])
	case "eval":
		err = cmdEval(os.Args[2:])
	case "spin":
		err = cmdSpin(os.Args[2:])
	case "canon":
		err = cmdCanon(os.Args[2:])
	case "sheets":
		err = cmdSheets(os.Args[2:])
	default:
		usage()
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "bowtie:", err)
		os.Exit(1)
	}
}

func usage() {
	fmt.Fprintln(os.Stderr, `usage:
  bowtie score  [-ratio 1.5] [-model m.json] [-sheet out.png] photo.jpg...
        score local photos; -sheet writes a contact sheet to eyeball
  bowtie run    [-model m.json] [-spin auto|always|never] [-max N] [-dry-run]
        score every pending stone in the catalogue database (DATABASE_URL) into bowtie_scores
  bowtie export -out stones.csv [-labelled] [-max N]
        measure stones and write features + the supplier's bow-tie remark to CSV
  bowtie train  -csv stones.csv [-labels gold.csv] -out model.json
        fit the calibration model and report held-out agreement
  bowtie spin   -ratio 1.5 URL
        grade one stone from its 360 alone (viewer link or any frame URL), frame by frame
  bowtie sheets -list stones.tsv -dir sheets [-seed 1]
        numbered grading sheets (12 upright stones a page) plus a manifest of ids
  bowtie eval   -csv stones.csv [-labels gold.csv] [-model m.json]
        agreement between scores and labels`)
	os.Exit(2)
}

func cmdScore(args []string) error {
	fs := flag.NewFlagSet("score", flag.ExitOnError)
	ratio := fs.Float64("ratio", 0, "certificate length/width, if known")
	modelPath := fs.String("model", "", "calibration model (from `bowtie train`)")
	sheet := fs.String("sheet", "", "write a contact sheet PNG, sorted by score")
	keep := fs.Bool("keep-order", false, "contact sheet in the order given instead of by score")
	netPath := fs.String("net", "", "grader network to use instead of the built-in one; \"none\" for the hand-built measure")
	fs.Parse(args)
	if err := chooseNet(*netPath); err != nil {
		return err
	}
	var m *bowtie.Model
	if *modelPath != "" {
		var err error
		if m, err = bowtie.LoadModel(*modelPath); err != nil {
			return err
		}
	}
	type row struct {
		File string `json:"file"`
		bowtie.Result
		Error string `json:"error,omitempty"`
		t     tile
	}
	var rows []row
	for _, p := range fs.Args() {
		r := row{File: p}
		b, err := os.ReadFile(p)
		if err != nil {
			return err
		}
		v, img, c, err := bowtie.AnalyseDebug(b)
		r.t = tile{img: img, c: c, y0: v.F.Y0}
		if err != nil {
			r.Error = err.Error()
			r.Result = bowtie.Combine(nil, bowtie.Meta{}, m)
		} else {
			r.Result = bowtie.Combine([]bowtie.View{v}, bowtie.Meta{Ratio: *ratio}, m)
			r.Features["aspect"], r.Features["solidity"] = v.Aspect, v.Solidity
		}
		rows = append(rows, r)
	}
	if *sheet != "" {
		if !*keep {
			sort.SliceStable(rows, func(i, j int) bool { return rows[i].Score < rows[j].Score })
		}
		tiles := make([]tile, len(rows))
		for i, r := range rows {
			tiles[i] = r.t
		}
		if err := writeSheet(*sheet, tiles); err != nil {
			return err
		}
	}
	enc := json.NewEncoder(os.Stdout)
	for _, r := range rows {
		enc.Encode(r)
	}
	return nil
}
