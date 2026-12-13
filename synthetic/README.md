# Synthetic data

The two synthetic batches live on Hugging Face: [saaaxxx/ward-watch-synthetic](https://huggingface.co/datasets/saaaxxx/ward-watch-synthetic) (revision `03ad532b3f5d3b59a3062676875fcaa79be5efd6`). Each folder here keeps its `manifest.json`. To restore the data files in place:

```bash
huggingface-cli download saaaxxx/ward-watch-synthetic --repo-type dataset --revision 03ad532b3f5d3b59a3062676875fcaa79be5efd6 --local-dir synthetic
```

`training/ward_synth.py` regenerates them from their seeds.
