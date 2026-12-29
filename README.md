# RepeatDescriber
Wrapper built around RepeatMasker to describe repeats of an input reference sequence

# Requirements
External tools
* Repeatmasker
Python libraries
* h5py
* Numpy
* Pandas
* Matplotlib
* Seaborn

# Quick install, activation and usage
Create new conda environment, activate it and install h5py and repeatmasker. e.g.:
```bash
conda create -n repeatmasker
conda activate repeatmasker
conda install h5py
conda install bioconda::repeatmasker
```

## Usage
```bash
python repeatmasker_plots.py \\
    --input genome.fa.out [--tbl genome.fa.tbl] \\
    [--outdir plots/] [--prefix ChrC] [--dpi 300]
```

## Supported input files

- *.out          - main RepeatMasker tabular output
- *.tbl          - summary table (optional; used for genome-level stats)
- *.align        - alignment file (optional; parsed if present)

## Output files

See in cglab_out folder for C. glabrata Chromosome C example output.
