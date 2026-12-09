{
  "part": "方向25 decision",
  "status": "NO_GO",
  "reason": "可比臂均未过；主臂(bias)首个失败门: blank_fp_le_150",
  "primary_arm_by_train_objective": "bias",
  "per_arm": {
    "bias": {
      "gates": {
        "all_class_recall_ge_95pct_v2b": true,
        "sign_recall_ge_95pct_v2b": true,
        "blank_fp_le_150": false,
        "global_drop_le_0.005": true,
        "f2_drop_le_0.005": true,
        "strictly_better_than_frontier": true
      },
      "recall_band": "1.00x_v2b_recall",
      "covered_frontier": [
        808.0,
        808.0,
        808.0
      ],
      "objective_train": 814439.0
    },
    "suppress": {
      "gates": {
        "all_class_recall_ge_95pct_v2b": true,
        "sign_recall_ge_95pct_v2b": true,
        "blank_fp_le_150": false,
        "global_drop_le_0.005": true,
        "f2_drop_le_0.005": true,
        "strictly_better_than_frontier": true
      },
      "recall_band": "1.00x_v2b_recall",
      "covered_frontier": [
        808.0,
        808.0,
        808.0
      ],
      "objective_train": 818395.0
    }
  },
  "metrics": {
    "bias": {
      "F2": 0.3887962555630557,
      "global": 0.33238737809978197,
      "blank_sign_fp": {
        "class": 19,
        "n_absent_frames": 32,
        "fp_pixels": 690,
        "fp_per_absent_frame": 21.5625,
        "frames_with_fp": 19
      },
      "sign_recall": {
        "gt": 12328,
        "tp": 4290,
        "recall": 0.34798831927319923
      },
      "truck_iou": 0.1662514750229448,
      "per_class_iou": {
        "1": 0.5211258629845991,
        "2": null,
        "3": null,
        "4": 0.1508159235006756,
        "5": 0.0,
        "6": 0.0,
        "7": 0.0,
        "8": 0.0,
        "9": 0.7920389116137488,
        "10": 0.01022070201156446,
        "11": 0.3126500615904963,
        "12": 0.6350235849056604,
        "13": 0.6226660570092533,
        "14": 0.4745782818097701,
        "15": 0.6616158414955613,
        "16": 0.1662514750229448,
        "17": 0.757769569661171,
        "18": 0.29181766932431347,
        "19": 0.25401148676653446
      }
    },
    "suppress": {
      "F2": 0.4071311542314515,
      "global": 0.3325136643903522,
      "blank_sign_fp": {
        "class": 19,
        "n_absent_frames": 32,
        "fp_pixels": 672,
        "fp_per_absent_frame": 21.0,
        "frames_with_fp": 16
      },
      "sign_recall": {
        "gt": 12328,
        "tp": 4290,
        "recall": 0.34798831927319923
      },
      "truck_iou": 0.16624619114707906,
      "per_class_iou": {
        "1": 0.5211249654820825,
        "2": null,
        "3": null,
        "4": 0.1508159235006756,
        "5": 0.0,
        "6": 0.0,
        "7": 0.0,
        "8": 0.0,
        "9": 0.7921566152599785,
        "10": 0.01022070201156446,
        "11": 0.31299313400704365,
        "12": 0.6357634411942895,
        "13": 0.6229273614266082,
        "14": 0.4746045555204049,
        "15": 0.662053748632617,
        "16": 0.16624619114707906,
        "17": 0.7577875571662783,
        "18": 0.29177067396730816,
        "19": 0.2542674253200569
      }
    }
  },
  "frontier": {
    "0.95x_v2b_recall": {
      "target_val_recall": 0.31340444516547694,
      "frontier_fp_total": {
        "bias": 729.0,
        "gate": 676.0,
        "minpix": 715.0
      }
    },
    "1.00x_v2b_recall": {
      "target_val_recall": 0.32989941596365996,
      "frontier_fp_total": {
        "bias": 808.0,
        "gate": 808.0,
        "minpix": 808.0
      }
    },
    "source_sha256": "df24a6e57a9e514c50251a97a97af31e5a1a4a32468ef2bcbb89f25fb2d63022",
    "unit": "frontier sign_fp_px is 78-frame mean; multiply by 78 to compare with 32-absent-frame integer total"
  },
  "test_access": "forbidden",
  "code_sha256": {
    "common.py": "950622a559056a28b5f715bc265dbdc666c1df12a6d13da572172873de51c287",
    "d25.py": "14cdcd1a29e55c467305766a975c99189aa32782d2c7356d8ba4017c4a590521",
    "config.json": "ed35a2f31eba5dd80fb59c86ca229afc9687eac3c07d73384e36cff097d3e62b"
  }
}
