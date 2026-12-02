# Dataset — Overall Performance

This folder contains the **4,540 prepared DSEC frames** used to evaluate the frozen ELF-Net checkpoint. The approximately 3.20 GiB archive includes motion-aware event representations, sparse LiDAR disparity, reference disparity, calibration files, and the evaluation splits and file manifest.

```
dataset/
  dsec_eval/
    splits-seq/test.txt
    zurich_city_10_a/            # also 10_b, 11_a, 11_b, 11_c
      flow-img/000000.png
      disparity/raw/000000.png
      disparity/event/000000.png
      calibration/*.yaml
  splits/test.txt               # all 4,540 frames
  splits/demo.txt               # six fixed smoke-test frames
  manifest.json                # sequence counts, byte size, split hash
  files.csv                    # relative paths, sizes and SHA-256
  verify.py
```

For event frame `k`, the reference file index is `2*k`; sparse and event-representation files retain index `k`. Images are 640×480. Input and reference disparities use uint16 PNG encoding at 1/256 pixel. Zero denotes invalid reference pixels. `flow-img` stores the prepared motion-aware event representation consumed by ELF-Net.

```bash
python verify.py              # every expected file exists and has its recorded size
python verify.py --hash       # additionally check all file SHA-256 values
```

The evaluator reads the prepared files from `dataset/dsec_eval/`. DSEC also provides the raw observations and their format specification through its [official dataset site](https://dsec.ifi.uzh.ch/) and [format documentation](https://dsec.ifi.uzh.ch/data-format/).

## Attribution and terms

DSEC is by Mathias Gehrig, Willem Aarents, Daniel Gehrig and Davide Scaramuzza. Its website distributes the dataset under **CC BY-SA 4.0**. The prepared DSEC files retain that attribution and license.

- Dataset: <https://dsec.ifi.uzh.ch/>
- License: <https://creativecommons.org/licenses/by-sa/4.0/>
- Paper: *DSEC: A Stereo Event Camera Dataset for Driving Scenarios*, IEEE Robotics and Automation Letters, 2021, DOI: 10.1109/LRA.2021.3068942.
- Related event-flow implementation: <https://github.com/uzh-rpg/E-RAFT>.

```bibtex
@article{Gehrig21ral,
  author={Mathias Gehrig and Willem Aarents and Daniel Gehrig and Davide Scaramuzza},
  title={DSEC: A Stereo Event Camera Dataset for Driving Scenarios},
  journal={IEEE Robotics and Automation Letters},
  year={2021},
  doi={10.1109/LRA.2021.3068942}
}
```
