# Local data and optional GPU encoding

The main CPU checks use derived numerical files under `reproduction/`. Run commands from the repository root.

## Official metadata

The source revisions, expected byte counts and hashes are listed in [research.yaml](../config/research.yaml). Obtain the actual files from the official source URLs and store them under `data/source/`. The collection file is distributed through Git LFS. Use the CSV payload that matches the recorded hash.

```bash
mkdir -p data/source
PYTHONPATH=src .venv/bin/python -m museum_relations metadata \
  --exhibitions data/source/MoMAExhibitions1929to1989.csv \
  --collection data/source/Artworks.csv \
  --output local_input/metadata-check
```

The `inventory`, `import-installations`, `review-queue` and `review-intake` commands handle source inventory and local review inputs. Each command accepts `--help`. Keep source photographs, review submissions and corresponding manifests inside ignored local directories.

## Optional GPU encoding

Use a CUDA-visible Python environment with PyTorch installed. Supply a verified image manifest, a fixed DINOv2 model checkout, matching weights and a checked weight registry. [Verified pilot model provenance](../config/model-provenance.json). Use the GPU identifier shown by the environment probe. The baseline public replay runs independently of this setup.

```bash
PYTHONPATH=src .venv/bin/python -m museum_relations environment \
  --output local_input/environment.json
PYTHONPATH=src .venv/bin/python -m museum_relations encode --help
```
