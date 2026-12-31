package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"

	"github.com/Calavera-New-York/bowtie-vision/internal/bowtie"
	"github.com/Calavera-New-York/bowtie-vision/internal/runner"
)

func cmdSpin(args []string) error {
	fs := flag.NewFlagSet("spin", flag.ExitOnError)
	ratio := fs.Float64("ratio", 0, "certificate length/width (needed to tell face-up frames from the rest)")
	quiet := fs.Bool("json", false, "print only the result as JSON")
	fs.Parse(args)
	if fs.NArg() != 1 {
		return fmt.Errorf("spin needs one URL")
	}
	sc := runner.NewScorer(nil, runner.SpinNever)
	frames := sc.Frames(context.Background(), runner.SpinSweep(fs.Arg(0)))
	var vs []bowtie.View
	for _, f := range frames {
		if f.Err != "" {
			if !*quiet {
				fmt.Fprintf(os.Stderr, "%-90s %s\n", f.URL, f.Err)
			}
			continue
		}
		vs = append(vs, f.View)
		if !*quiet {
			fmt.Fprintf(os.Stderr, "%-90s outline %.2f  gradable %.2f  grade %.2f\n", f.URL, f.View.Aspect, f.View.Gradable, f.View.Grade)
		}
	}
	r := struct{ Result bowtie.Result }{bowtie.CombineSpin(vs, bowtie.Meta{Ratio: *ratio})}
	return json.NewEncoder(os.Stdout).Encode(r.Result)
}
