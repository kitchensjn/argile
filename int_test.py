import argile
import pandas as pd


demes = pd.read_csv("/Users/jameskitchens/Documents/GitHub/argile/example_dataset/demes.tsv", sep="\t")
connections = pd.read_csv("/Users/jameskitchens/Documents/GitHub/argile/example_dataset/connections.tsv", sep="\t")
samples = pd.read_csv("/Users/jameskitchens/Documents/GitHub/argile/example_dataset/samples.tsv", sep="\t")

world_map = argile.WorldMap(demes, connections, samples)

print(world_map)