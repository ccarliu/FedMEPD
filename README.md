# FedMEPD

Implemention of paper "Federated Modality-specific Encoders and Partially Personalized Fusion Decoder for Multimodal Brain Tumor Segmentation"
![image](https://github.com/user-attachments/assets/7de88c25-8823-4c07-b774-d164a863fcc5)

## Dataset

1. [BraTS 2018 and 2020](https://drive.google.com/drive/folders/1AwLwGgEBQwesIDTlWpubbwqxxd8brt5A?usp=sharing)
2. [HaNSeg](https://zenodo.org/records/7442914)

## Training and evaluation (revised per-site 6/2/2 protocol)

This revision changes the public evaluation protocol for future runs. The earlier c8
implementation reused the post-training tail for validation and inference.
This code does not establish how the published numbers were produced.
The [original pretrained weights](https://drive.google.com/drive/folders/1lAW-QM_zA_fw_7Zd1iBZowr0SKaqLSJz?usp=sharing)
predate the new split metadata and cannot provide independent evaluation under this protocol.

1. Install the original dependencies with `pip install -r requirements.txt`. Prepare
   the BraTS root containing `vol/` and `seg/`. Check the site CSVs with
   `python3 check_splits.py` (standard library only, no images needed).
2. Train from scratch with `bash run.sh /path/to/data BRATS2018 run01` on the original
   four-GPU setup. Use a separate root and run name for BRATS2020.
3. Freeze all choices using validation only. Use `bash test.sh /path/to/data BRATS2018 0 ./results/run01/model_files/server_model_best.pth`
   for the server. For clients, use the site number 1?8 and its highest-round
   saved best checkpoint from that run. Each such file records a validation improvement.
   Keep the original run folder intact. Test outputs go under `test_results/run01/`.

Each local roster is sorted and shuffled with a private Python RNG (seed 3).
For N IDs, the train/validation/test boundaries are 0, floor(3N/5), floor(4N/5), N.
Checkpoints carry dataset, site, setting and a partition fingerprint.
The training mask list now skips the server entry to match inference. The server
checkpoint spelling is now server_model_best.pth. Both scripts resolve rosters
relative to this repository. The auxiliary BRATS2018 m1/m2/m3 paths use site
rosters from 18_c4_c6 only. The separate pooled val.csv and test.csv are unused.
Verify patient identities and all comparisons independently before reporting scores.
