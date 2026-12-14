<div align="center">

<h1>TriEgo: A Triplet Reciprocal Framework for Egocentric Video Understanding, Scene Reconstruction, and Motion Estimation</h1>
<div>
    <h4 align="center"> 
        • <a href="https://winkness.github.io/Triego/" target='_blank'>[Paper]</a> • <a href="https://github.com/Winkness/Triego" target='_blank'>[Code]</a> • <a href="https://github.com/Winkness/Triego" target='_blank'>[Data-toolkit]</a> •
    </h4>
</div>
</div>

![framework](./fig/fig1_00.png)
# To do list
- 2026/12/1 Environmental Description.
- 2026/12/2-x Data-Toolkit (Updating...).
- 2026/12/x Egocentric Video Understanding Part.
- 2026/12/x BIG-Ego Part.
- 2026/12/x 3R Part.
- 2026/12/x Checkpoints.
# Requirements
-Pytorch 2.7.1+cu128
# Clone Repository
```shell
git clone https://github.com/Winkness/Triego.git
cd Triego
```
# Get Started 
```shell
conda create -n TriEgo python==3.12.0
conda activate TriEgo
pip install -r requirements.txt
```
- Please download the necessary datasets：ADT,AMASS,BABEL.
- Please refer to the instructions for [EgoAllo](https://github.com/brentyi/egoallo), [Qwen3.6](https://huggingface.co/Qwen/Qwen3.6-35B-A3B), [HaMeR](https://github.com/geopavlakos/hamer) and [Human3R](https://github.com/fanegg/Human3R) regarding the necessary environment configuration.
# Datasets
- [AMASS](https://amass.is.tue.mpg.de/)
- [BABEL](https://github.com/abhinanda-punnakkal/BABEL)
- [ADT](https://www.projectaria.com/datasets/adt/)
# Data-Toolkit
Obtain ADT data applicable to the human body of the smplh model
```shell
cd Data-Toolkit
# Change the path and switch to all sequences that contain Skeleton_T.json
python transfer.py
```
![sample](./fig/sample.png)
# Citation

If you find TriEgo useful in your research or refer to the provided baseline results, please star ⭐ this repository and consider citing
```
xxx
```
# Acknowledgement
# We build upon the following outstanding open-source projects:
## Pretrained Model
- [Qwen3.6-35b-a3b](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)
- [Cosmos Nano](https://huggingface.co/nvidia/Cosmos3-Nano)
## Datasets
- [AMASS](https://amass.is.tue.mpg.de/)
- [BABEL](https://github.com/abhinanda-punnakkal/BABEL)
- [ADT](https://www.projectaria.com/datasets/adt/)
