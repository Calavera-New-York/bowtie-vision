package main

import (
	"bufio"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"strconv"
	"strings"

	"github.com/Calavera-New-York/bowtie-vision/internal/bowtie"
)

// canon dumps each stone's pose-normalised view for training outside Go:
// <out>.bin holds, per stone, W*H luminance bytes then W*H inside-mask bytes;
// <out>.rgb holds, per stone, the CropW x CropH colour crop (RGB bytes);
// <out>.jsonl holds one line per stone, in the same order, with id and
// measurements.
func cmdCanon(args []string) error {
	fs := flag.NewFlagSet("canon", flag.ExitOnError)
	list := fs.String("list", "", "file of lines: id<TAB>photo path<TAB>certificate ratio")
	out := fs.String("out", "canon", "output prefix")
	fs.Parse(args)
	bowtie.UseNet(nil) // exporting crops needs the outline, not a grade
	f, err := os.Open(*list)
	if err != nil {
		return err
	}
	defer f.Close()
	bin, err := os.Create(*out + ".bin")
	if err != nil {
		return err
	}
	defer bin.Close()
	rgb, err := os.Create(*out + ".rgb")
	if err != nil {
		return err
	}
	defer rgb.Close()
	rw := bufio.NewWriterSize(rgb, 1<<20)
	defer rw.Flush()
	idx, err := os.Create(*out + ".jsonl")
	if err != nil {
		return err
	}
	defer idx.Close()
	bw, iw := bufio.NewWriterSize(bin, 1<<20), bufio.NewWriter(idx)
	defer bw.Flush()
	defer iw.Flush()
	n, bad := 0, 0
	sc := bufio.NewScanner(f)
	buf := make([]byte, 2*bowtie.W*bowtie.H)
	for sc.Scan() {
		p := strings.Split(sc.Text(), "\t")
		if len(p) < 3 {
			continue
		}
		ratio, _ := strconv.ParseFloat(p[2], 64)
		b, err := os.ReadFile(p[1])
		if err != nil {
			bad++
			continue
		}
		v, c, crop, err := bowtie.AnalyseCrop(b)
		if err != nil {
			bad++
			continue
		}
		for k := range c.L {
			buf[k] = uint8(c.L[k])
			buf[bowtie.W*bowtie.H+k] = 0
			if c.In[k] {
				buf[bowtie.W*bowtie.H+k] = 1
			}
		}
		bw.Write(buf)
		rw.Write(crop)
		line, _ := json.Marshal(map[string]any{"id": p[0], "ratio": ratio, "aspect": v.Aspect,
			"solidity": v.Solidity, "cropped": v.Cropped, "raw": v.F.Raw, "zone": v.F.Zone, "y0": v.F.Y0})
		iw.Write(line)
		iw.WriteByte('\n')
		n++
	}
	fmt.Fprintf(os.Stderr, "%d stones written, %d unreadable\n", n, bad)
	return nil
}
