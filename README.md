# FedMEPD

## FedMEPD | Author notice on published results

**31 December 2026** · [Medical Image Analysis 106 (2025), 103759](https://doi.org/10.1016/j.media.2025.103759)

> [!IMPORTANT]
> Please disregard the six asterisks in the `Ours` rows of Table 2. We also found discrepancies in several published client averages. Please treat the recalculations below as provisional until we verify them against the original experimental records.

### Table 2 — Significance markers

Section 4.1 describes the Wilcoxon signed-rank test for paired comparisons between each baseline and FedMEPD. Because FedMEPD (`Ours`) is the reference method, no asterisks should appear in its own rows.

| Dataset | Columns in the `Ours` row where the asterisk should be removed |
| --- | --- |
| BraTS 2018 | `Avg` |
| BraTS 2020 | `C`, `T2`, `F/C`, `F/T1/T2`, `Avg` |

We used the first row of each dataset (`Local models`) as a template for the `Ours` row. The asterisks appear to have been carried over when we replaced the numerical values. Their positions match exactly across the two rows in both datasets.

We verified that the Wilcoxon signed-rank tests comparing each baseline method with FedMEPD in Table 2 were performed correctly. The error was confined to the six asterisks inadvertently retained in the `Ours` rows during table preparation.

### Tables 1, 7 and 8 — Client averages

The seven largest discrepancies in mean Dice scores (mDSC) are shown below. We averaged the published client scores with equal weights and excluded the server. We used all eight clients in Table 1, the four shared clients specified in the Table 7 footnote, and the CT and MRI clients in Table 8.

| Table | Dataset or setting | Method | Published (%) | Recalculated from printed values (%) |
| --- | --- | --- | ---: | ---: |
| 1 | BraTS 2018 | RFNet | 65.87 | 63.63 |
| 1 | BraTS 2018 | FedNorm | 59.97 | 59.85 |
| 1 | BraTS 2020 | RFNet | 70.33 | 68.01 |
| 7 | 2 × 4 | FedCostWAvg | 63.58 | 64.59 |
| 7 | 2 × 6 | FedMEPD (`Ours`) | 74.13 | 74.38 |
| 7 | 3 × 4 | IOP-FL | 66.27 | 65.74 |
| 8 | HaN-Seg | perFL | 50.80 | 51.30 |

Four published baseline averages were higher than our recalculations and two were lower. FedMEPD’s published average in the 2 × 6 setting was 0.25 percentage points lower. Using the displayed values, the six recalculated baseline averages were 7.89–16.78 percentage points below FedMEPD in their respective settings. **The top two methods and their order remained unchanged in each comparison.**

Some averages may have been carried over from earlier manuscript versions when we updated the client results. We have yet to confirm the cause.

We apologize for the confusion. We will update this notice as we verify the client averages and link to any correction published by the journal.

---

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
