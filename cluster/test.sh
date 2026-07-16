#!/bin/bash

modeldir="/scratch/ljareno/gMCS-Net/results/LELO/" # folder to store results

conda activate /scratch/ljareno/gMCS-Net/envs/gMCS-Net # conda environment path

python -u "/scratch/ljareno/gMCS-Net/code/python/test_LELO.py" > $modeldir"test_LELO.log" 